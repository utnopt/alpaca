"""Construct candidate cells for the convex envelope of ``f(x, y) = x*y``.

The implementation follows Locatelli's KKT construction.  Vertices and polygon
edges with a strictly convex restriction of ``x*y`` are the generators.  For
each admissible generator set ``J`` of size two or three, the module derives a
cell and the corresponding analytical expression of the envelope.  The domain
may be non-convex; every candidate cell is intersected with the input polygon.

Paper A:
    Polyhedral subdivisions and functional forms for the convex envelopes of
    bilinear, fractional and other bivariate functions over general polytopes.
Paper B:
    Convex envelopes of bivariate functions through the solution of KKT systems.
"""

from dataclasses import dataclass, field
import math
import textwrap
from itertools import combinations
from mpmath.libmp.libhyper import NoConvergence
import shapely.geometry as sg

from sympy import Eq, Ge, Gt, linsolve
import gurobipy as gp
from tqdm import tqdm
import numpy as np
from scipy.spatial import ConvexHull

import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import Polygon as PolygonPatch

from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box
from shapely.ops import split
from shapely.geometry import LineString




def plot_cell(cell_inequality_sets, polygon, functional=None):
    """Plot the union of one functional's candidate cells inside ``polygon``.

    ``cell_inequality_sets`` may be one cell's inequalities or several cells
    sharing the same analytical functional.  The latter are merged for
    presentation only; candidate cells remain separate in ``all_solutions``.
    """
    x, y = sp.symbols('x y', real=True)

    if cell_inequality_sets and hasattr(cell_inequality_sets[0], "lhs"):
        cell_inequality_sets = [cell_inequality_sets]

    polygon_vertices = np.array([[v.x, v.y] for v in polygon.vertex_sequence] + [[polygon.vertex_sequence[0].x, polygon.vertex_sequence[0].y]])

    # Use one common grid for the polygon mask and all symbolic inequalities.

    padding = 0.2

    x_min = polygon_vertices[:, 0].min() - padding
    x_max = polygon_vertices[:, 0].max() + padding
    y_min = polygon_vertices[:, 1].min() - padding
    y_max = polygon_vertices[:, 1].max() + padding

    resolution = 800

    x_values = np.linspace(x_min, x_max, resolution)
    y_values = np.linspace(y_min, y_max, resolution)

    X, Y = np.meshgrid(x_values, y_values)

    # Mask of the original, possibly non-convex polygon.

    points = np.column_stack((X.ravel(), Y.ravel()))

    polygon_path = Path(polygon_vertices)

    mask_P = polygon_path.contains_points(
        points,
        radius=scaled_tolerance(*polygon_vertices.ravel())
    ).reshape(X.shape)

    # Union the cells carrying the same functional.  This representation also
    # handles non-convex or disconnected unions without changing the solver's
    # individual convex candidate cells.
    mask_intersection = np.zeros(X.shape, dtype=bool)
    for cell_inequalities in cell_inequality_sets:
        mask_C = np.ones(X.shape, dtype=bool)
        for inequality in cell_inequalities:
            inequality_function = sp.lambdify(
                (x, y),
                inequality,
                modules="numpy"
            )
            current_mask = inequality_function(X, Y)
            current_mask = np.broadcast_to(
                np.asarray(current_mask, dtype=bool),
                X.shape
            )
            mask_C &= current_mask
        mask_intersection |= mask_C & mask_P

    fig, ax = plt.subplots(figsize=(7, 6))

    # Shade the feasible union and show its exterior boundary only.
    ax.contourf(
        X,
        Y,
        mask_intersection.astype(float),
        levels=[0.5, 1.5],
        alpha=0.5
    )

    polygon_patch = PolygonPatch(
        polygon_vertices,
        closed=True,
        fill=False,
        edgecolor="black",
        linewidth=2,
        label=r"$P$"
    )
    ax.add_patch(polygon_patch)

    ax.contour(
        X,
        Y,
        mask_intersection.astype(float),
        levels=[0.5],
        linewidths=1.5,
        linestyles="--",
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    title = "C ∩ P"
    if functional is not None:
        # Round only the copy used for display; envelope calculations retain
        # the full-precision symbolic functional.
        display_functional = functional.xreplace({
            value: sp.Float(round(float(value), 2), 2)
            for value in sp.preorder_traversal(functional)
            if isinstance(value, sp.Float)
        })
        functional_text = textwrap.fill(
            sp.sstr(display_functional),
            width=75,
            break_long_words=False,
            break_on_hyphens=False,
        )
        title += f"\nfunctional: {functional_text}"
    ax.set_title(title, fontsize=8 if functional is not None else None)
    ax.grid(alpha=0.2)

    plt.show()


def group_cells_by_functional(solutions):
    """Group candidate-cell inequalities by exactly identical functionals."""
    groups = []
    for _, cell_inequalities, functional in solutions:
        for representative, cell_sets in groups:
            if sp.simplify(functional - representative) == 0:
                cell_sets.append(cell_inequalities)
                break
        else:
            groups.append((functional, [cell_inequalities]))
    return groups


def get_active_point_from_generator(generator, a, b):
    """Return the contact point selected by the supporting slope ``(a, b)``.

    A vertex is constant.  On an edge, the stationary point of
    ``xy - a*x - b*y`` is clamped to the edge endpoints; this is the piecewise
    definition of ``x_k(alpha)`` in equations (5)--(8) of Paper B.
    """
    if isinstance(generator, Vertex):
        x_r = generator.x
        y_r = generator.y
    else:
        x_r = (a + generator.m * b - generator.q) / (2 * generator.m)
        if x_r < generator.v1.x:
            x_r = generator.v1.x
        if x_r > generator.v2.x:
            x_r = generator.v2.x
        y_r = generator.m * x_r + generator.q

    return x_r, y_r


def scaled_tolerance(*values, relative=1e-12):
    """Return a roundoff allowance with the units of ``values``.

    The relative part preserves scale invariance.  The machine-epsilon floor
    covers cancellation near zero without imposing a problem-scale absolute
    tolerance (which previously broke the ``small_scale`` instance).
    """
    scale = max((abs(float(value)) for value in values), default=0.0)
    return max(relative * scale, 64 * np.finfo(float).eps * max(1.0, scale))


def roundoff_tolerance(*values):
    """Return an allowance for floating-point evaluation roundoff only."""
    scale = max((abs(float(value)) for value in values), default=0.0)
    return 64 * np.finfo(float).eps * max(1.0, scale)


def active_point_is_strictly_inside_edge(edge, x_coordinate):
    # A repeated root evaluated by the ten-digit fallback can place an exact
    # endpoint contact roughly 1e-8 edge lengths inside the segment.  Exclude
    # that numerical sliver as the lower-dimensional endpoint case it is.
    edge_length_x = edge.v2.x - edge.v1.x
    tolerance = max(
        ACTIVE_POINT_REL_TOL * edge_length_x,
        roundoff_tolerance(edge.v1.x, edge.v2.x, x_coordinate),
    )
    return edge.v1.x + tolerance < x_coordinate < edge.v2.x - tolerance


def is_numerically_real(root):
    return abs(float(sp.im(root))) <= scaled_tolerance(float(sp.re(root)))


def numerical_polynomial_roots(poly):
    """Compute accurate roots, with a fallback for ill-conditioned multiples.

    ``nroots`` may fail to certify high precision for repeated roots even after
    many iterations.  Ten digits are sufficient for the fallback because every
    returned candidate is subsequently checked against the KKT conditions.
    """
    try:
        return sp.nroots(poly, n=20, maxsteps=1000)
    except NoConvergence:
        return sp.nroots(poly, n=10, maxsteps=1000)


def feasibility_outside_J_generators(generator_in_J, generators_outside_J, a, b):
    """Check the inactive-generator inequalities for a candidate KKT solution.

    All generators in ``J`` have the same eta value.  It therefore suffices to
    compare one active generator with every generator outside ``J``.
    """
    x_k, y_k = get_active_point_from_generator(generator_in_J, a, b)

    for generator_outside_J in generators_outside_J:
        x_r, y_r = get_active_point_from_generator(generator_outside_J, a, b)

        eta_k = float(x_k * y_k - a * x_k - b * y_k)
        eta_r = float(x_r * y_r - a * x_r - b * y_r)
        if eta_k > eta_r + scaled_tolerance(eta_k, eta_r):
            return False

    return True


def satisfies_all(point, inequalities, tolerance=None):
    """Evaluate all cell inequalities at a point with feasibility tolerance.

    Returns ``(False, 'undefined')`` if a rational expression has a denominator
    close to zero, and ``(False, 'violation')`` for an ordinary failed bound.
    This distinction is used by the validation summary.
    """
    if tolerance is None:
        tolerance = FEAS_TOL

    symbols = set().union(
        *(ineq.free_symbols for ineq in inequalities)
    )

    coordinates = {"x": point[0], "y": point[1]}
    substitutions = {
        symbol: coordinates[symbol.name]
        for symbol in symbols
        if symbol.name in coordinates
    }

    for ineq in inequalities:
        expressions = (ineq.lhs, ineq.rhs)

        for expr in expressions:
            denominator = sp.denom(sp.together(expr))

            if abs(float(denominator.subs(substitutions))) <= tolerance:
                return False, 'undefined'

        # Relax lower bounds downward and upper bounds upward.
        bound_tolerance = -tolerance if isinstance(ineq, (Ge, Gt)) else tolerance
        ineq_numeric = ineq.func(ineq.lhs, ineq.rhs + bound_tolerance)
        if not ineq_numeric.subs(substitutions):
            return False, 'violation'


    return True, None


def edge_geometry(edge):
    """Use exact decimal coordinates when forming KKT polynomials."""
    x1, y1, x2, y2 = (sp.Rational(str(value)) for value in
                      (edge.v1.x, edge.v1.y, edge.v2.x, edge.v2.y))
    slope = (y2 - y1) / (x2 - x1)
    return slope, y1 - slope * x1, x1, x2


def edge_contact(edge, a, b):
    """Return the unrestricted contact and the edge's geometry."""
    m, q, left, right = edge_geometry(edge)
    return (a + m * b - q) / (2 * m), m, q, left, right


def edge_relations(m1, q1, m2, q2):
    """Return the relations a = beta1*b + beta0 for equal edge minima."""
    if m1 == m2:
        return [] if q1 == q2 else [(m1, (q1 + q2) / 2)]

    r1, r2 = sp.sqrt(m1), sp.sqrt(m2)
    return [(sign * r1 * r2, (r1 * q2 + sign * r2 * q1) / (r1 + sign * r2))
            for sign in (1, -1)]


def vertex_eta(vertex, a, b):
    vx, vy = sp.Rational(str(vertex.x)), sp.Rational(str(vertex.y))
    return vx * vy - a * vx - b * vy


def rational_polynomial(expression, parameter):
    """Preserve exact coefficients and round irrational ones at high precision.

    Expand first so cancellations on the algebraic edge branches occur before
    approximating any coefficients. A rational polynomial can isolate repeated
    real roots without the convergence problems of numerical root iteration.
    """
    poly = sp.Poly(expression, parameter)
    if poly.domain.is_QQ or poly.domain.is_ZZ:
        return poly
    coefficients = [sp.Rational(value.evalf(35)) for value in poly.all_coeffs()]
    return sp.Poly.from_list(coefficients, parameter, domain=sp.QQ)


def feasible_parameter_intervals(parameter, a, b, active_edges, active_eta, outside):
    """Split at inactive edge transitions and solve each univariate KKT system."""
    feasible = sp.S.Reals
    for edge in active_edges:
        contact, _, _, left, right = edge_contact(edge, a, b)
        for expression in (contact - left, right - contact):
            poly = rational_polynomial(expression, parameter)
            feasible = feasible.intersect(sp.Union(*sp.solve_poly_inequality(poly, ">")))
            if feasible.is_empty:
                return []

    outside_edges = [edge_contact(g, a, b) for g in outside if isinstance(g, Edge)]
    for vertex in (g for g in outside if isinstance(g, Vertex)):
        poly = rational_polynomial(vertex_eta(vertex, a, b) - active_eta, parameter)
        feasible = feasible.intersect(sp.Union(*sp.solve_poly_inequality(poly, ">=")))
        if feasible.is_empty:
            return []

    transitions = set()
    for contact, _, _, left, right in outside_edges:
        for endpoint in (left, right):
            poly = rational_polynomial(contact - endpoint, parameter)
            if poly.degree() > 0:
                transitions.update(poly.real_roots(radicals=False))

    components = []
    cuts = [-sp.oo, *sorted(transitions), sp.oo]
    for lower, upper in zip(cuts, cuts[1:]):
        interval = feasible.intersect(sp.Interval(lower, upper))
        if interval.is_empty:
            continue
        if lower == -sp.oo:
            sample = 0 if upper == sp.oo else sp.floor(upper) - 1
        elif upper == sp.oo:
            sample = sp.ceiling(lower) + 1
        else:
            sample = (lower + upper).evalf(35) / 2

        for contact, m, q, left, right in outside_edges:
            contact_at_sample = contact.subs(parameter, sample).evalf(35)
            if contact_at_sample < left:
                eta = left * (m * left + q) - a * left - b * (m * left + q)
            elif contact_at_sample > right:
                eta = right * (m * right + q) - a * right - b * (m * right + q)
            else:
                eta = -m * contact**2 - b * q
            poly = rational_polynomial(eta - active_eta, parameter)
            interval = interval.intersect(sp.Union(*sp.solve_poly_inequality(poly, ">=")))
            if interval.is_empty:
                break
        components.append(interval)

    solution = sp.Union(*components)
    # An isolated parameter gives a single contact segment, with no area.
    if isinstance(solution, sp.Interval):
        return [solution]
    return [component for component in solution.args if isinstance(component, sp.Interval)]


def interval_bounds(interval, numerator, denominator=sp.S.One, positive=True):
    """Map interval endpoints through a ratio of known denominator sign."""
    bounds = []
    if interval.start != -sp.oo:
        compare = sp.Gt if interval.left_open else sp.Ge
        difference = numerator - interval.start.evalf(25) * denominator
        bounds.append(compare(sp.expand(difference if positive else -difference), 0, evaluate=False))
    if interval.end != sp.oo:
        compare = sp.Lt if interval.right_open else sp.Le
        difference = numerator - interval.end.evalf(25) * denominator
        bounds.append(compare(sp.expand(difference if positive else -difference), 0, evaluate=False))
    return bounds


def contact_triangle_inequalities(contacts):
    """Return half-planes for a full-dimensional triangle of KKT contacts."""
    points = np.asarray(contacts, dtype=float)
    origin = points.min(axis=0)
    span = points.max(axis=0) - origin
    if np.any(span == 0):
        return []
    normalized = (points - origin) / span
    if abs(np.linalg.det(normalized[1:] - normalized[0])) <= DEGENERACY_TOL:
        return []
    x, y = sp.symbols("x y", real=True)
    x_scaled, y_scaled = (x - origin[0]) / span[0], (y - origin[1]) / span[1]
    return [a * x_scaled + b * y_scaled + c <= 0
            for a, b, c in ConvexHull(normalized).equations]


def has_2d_intersection(vertex_sequence, inequalities):
    """Return whether a linear cell intersects the polygon with positive area.

    Each inequality is converted to a half-plane and clipped against the
    possibly non-convex polygon.  Lower-dimensional contacts are deliberately
    discarded because the envelope on their boundary follows by continuity.
    """
    x, y = sp.symbols('x y', real=True)
    polygon = ShapelyPolygon([(float(v.x), float(v.y)) for v in vertex_sequence])

    if not polygon.is_valid:
        polygon = polygon.buffer(0)

    if polygon.is_empty:
        return False

    intersection = polygon

    # Bounding box etwas vergrößern.
    minx, miny, maxx, maxy = polygon.bounds

    scale = max(maxx - minx, maxy - miny)
    if scale == 0:
        return False
    margin = 10 * scale
    area_tolerance = scaled_tolerance(scale * scale)

    bounding_box = box(
        minx - margin,
        miny - margin,
        maxx + margin,
        maxy + margin,
    )

    for inequality in inequalities:

        # Normalize the boundary as lhs - rhs = 0.
        expr = sp.expand(inequality.lhs - inequality.rhs)

        poly = sp.Poly(expr, x, y)

        if poly.total_degree() > 1:
            raise ValueError(
                f"Ungleichung ist nicht linear: {inequality}"
            )

        a = float(expr.coeff(x))
        b = float(expr.coeff(y))
        c = float(expr.subs({x: 0, y: 0}))

        # A constant inequality either keeps or removes the whole intersection.
        coefficient_scale = max(abs(a), abs(b))
        if coefficient_scale == 0:
            if not bool(inequality.func(expr, 0)):
                return False
            continue
        # Small nonzero coefficients still describe a half-plane. Normalize
        # before clipping so the feasibility tolerance has geometric units.
        a, b, c = a / coefficient_scale, b / coefficient_scale, c / coefficient_scale

        # Construct a line long enough to split the enlarged bounding box.
        if abs(b) > abs(a):
            x1 = minx - margin
            x2 = maxx + margin

            y1 = -(a * x1 + c) / b
            y2 = -(a * x2 + c) / b

        else:
            y1 = miny - margin
            y2 = maxy + margin

            x1 = -(b * y1 + c) / a
            x2 = -(b * y2 + c) / a

        line = LineString([
            (x1, y1),
            (x2, y2),
        ])

        # Bounding Box durch die Gerade teilen.
        pieces = split(bounding_box, line)

        valid_pieces = []

        for piece in pieces.geoms:
            p = piece.representative_point()

            value = a * p.x + b * p.y + c

            if isinstance(
                inequality,
                (sp.core.relational.LessThan,
                 sp.core.relational.StrictLessThan)
            ):
                valid = value <= scaled_tolerance(a * p.x, b * p.y, c)

            elif isinstance(
                inequality,
                (sp.core.relational.GreaterThan,
                 sp.core.relational.StrictGreaterThan)
            ):
                valid = value >= -scaled_tolerance(a * p.x, b * p.y, c)

            else:
                raise ValueError(
                    f"Nicht unterstützte Bedingung: {inequality}"
                )

            if valid:
                valid_pieces.append(piece)

        if not valid_pieces:
            return False

        halfplane = valid_pieces[0]

        intersection = intersection.intersection(halfplane)

        if intersection.is_empty:
            return False

        if intersection.area <= area_tolerance:
            return False

    return intersection.area > area_tolerance

@dataclass(frozen=True)
class Vertex:
    """A polygon vertex and a constant generator in Locatelli's construction."""
    x: float
    y: float


@dataclass(frozen=True)
class Edge:
    """A polygon edge represented by ``y = m*x + q`` when non-vertical."""
    v1: Vertex
    v2: Vertex
    m: float = field(init=False)
    q: float = field(init=False)

    def __post_init__(self):
        # Ordering endpoints by x makes the three edge domains unambiguous.
        if self.v1.x > self.v2.x:
            tmp = self.v1
            object.__setattr__(self, "v1", self.v2)
            object.__setattr__(self, "v2", tmp)

        if self.v1.x == self.v2.x:
            # Vertical edges are linear restrictions of x*y and are therefore
            # not strictly convex edge generators for this particular function.
            m = math.nan
            q = math.nan
        else:
            m = (self.v2.y - self.v1.y) / (self.v2.x - self.v1.x)
            q = self.v1.y - m * self.v1.x

        object.__setattr__(self, "m", m)
        object.__setattr__(self, "q", q)


def vertex_lies_on_edge_line(vertex, edge):
    """Return whether ``vertex`` lies on the supporting line of ``edge``."""
    slope_term = edge.m * vertex.x
    lhs = slope_term + edge.q
    return abs(lhs - vertex.y) <= roundoff_tolerance(slope_term, edge.q, vertex.y)


@dataclass(frozen=True)
class Polygon:
    """Polygon boundary data; ``vertex_sequence`` preserves cyclic adjacency."""
    vertex_sequence: tuple[Vertex, ...]
    vertices: frozenset[Vertex] = field(init=False)
    edges: frozenset[Edge] = field(init=False)
    is_ortho: bool = field(init=False)


    def __post_init__(self):
        vertices = frozenset(self.vertex_sequence)
        object.__setattr__(self, "vertices", vertices)

        n = len(self.vertices)
        edges = frozenset(
            Edge(self.vertex_sequence[i], self.vertex_sequence[(i + 1) % n])
            for i in range(n)
        )
        object.__setattr__(self, "edges", edges)

        is_ortho = True
        for e in edges:
            if e.v1.x != e.v2.x and e.v1.y != e.v2.y:
                is_ortho = False
                break
        object.__setattr__(self, "is_ortho", is_ortho)


class EnvelopePolygonalDomain:
    """Derive, plot, and validate all envelope cells."""

    def __init__(self, polygon: Polygon):
        self.polygon = polygon
        self.generators = self._determine_generators()

        solutions_two_elements_J = self._two_elements_J()
        solutions_three_elements_J = self._three_elements_J()

        self.all_solutions = solutions_two_elements_J + solutions_three_elements_J

        for functional, cell_inequality_sets in group_cells_by_functional(self.all_solutions):
            plot_cell(cell_inequality_sets, self.polygon, functional)

        self._validation()

    def _validation(self):
        """Compare analytical cells with a discretized lifted convex hull.

        A normalized lifted sampling of the polygon only approximates the true
        reference, so the reported errors depend on
        ``VALIDATION_DISCRETIZATION``.
        Cell coverage, invalid functional values, and disagreements between
        overlapping cells are checked independently of that reference error.
        """
        # read discretization and polygon bounds
        dx = VALIDATION_DISCRETIZATION
        dy = VALIDATION_DISCRETIZATION
        minx = min(v.x for v in self.polygon.vertices)
        miny = min(v.y for v in self.polygon.vertices)
        maxx = max(v.x for v in self.polygon.vertices)
        maxy = max(v.y for v in self.polygon.vertices)
        x_span = maxx - minx
        y_span = maxy - miny
        coordinate_span = max(abs(x_span), abs(y_span))
        validation_tolerance = max(
            DEGENERACY_TOL * coordinate_span,
            roundoff_tolerance(minx, miny, maxx, maxy),
        )
        shapely_polygon = sg.Polygon((v.x, v.y) for v in self.polygon.vertex_sequence)

        # construct grid and store all 3D points over polygon
        x_vals = np.arange(minx, maxx + dx, dx)
        y_vals = np.arange(miny, maxy + dy, dy)
        evaluation_points = []
        for x in x_vals:
            for y in y_vals:
                p = sg.Point(x, y)
                if shapely_polygon.covers(p):
                    evaluation_points.append([p.x, p.y, p.x * p.y])
        evaluation_points = np.array(evaluation_points)

        # A Cartesian grid generally misses sloped boundaries and may even miss
        # vertices when a side length is not an integer multiple of the step.
        # Include a step-size-controlled sampling of every polygon edge in the
        # lifted reference hull.
        def normalized_lift(x_coordinate, y_coordinate):
            normalized_x = (x_coordinate - minx) / x_span
            normalized_y = (y_coordinate - miny) / y_span
            return [normalized_x, normalized_y, normalized_x * normalized_y]

        reference_points = [
            normalized_lift(x_coordinate, y_coordinate)
            for x_coordinate, y_coordinate, _ in evaluation_points
        ]
        for edge in self.polygon.edges:
            x_distance = abs(edge.v2.x - edge.v1.x)
            y_distance = abs(edge.v2.y - edge.v1.y)
            number_of_steps = max(1, math.ceil(max(x_distance / dx, y_distance / dy)))
            for step in range(number_of_steps + 1):
                weight = step / number_of_steps
                x_coordinate = edge.v1.x + weight * (edge.v2.x - edge.v1.x)
                y_coordinate = edge.v1.y + weight * (edge.v2.y - edge.v1.y)
                reference_points.append(normalized_lift(x_coordinate, y_coordinate))
        reference_points = np.unique(np.asarray(reference_points), axis=0)

        # The lower surface of this 3D hull is the discretized reference
        # envelope.  Finer grids improve it but increase the LP workload.
        hull = ConvexHull(reference_points)

        # for each 2D point from polygon compute minimal z-coordinate in approximate convex hull and
        # compare to computed analytical result
        hull_ineqs = hull.equations  # consider hull facets
        error = 0
        maximum_absolute_error = 0
        compared_points = 0
        minimum_reference_value = math.inf
        maximum_reference_value = -math.inf
        undefined_points = 0
        infeasible_points = 0
        largest_cell_difference = 0
        has_multiple_valid_cells = False
        nan_counter = 0
        invalid_value_counter = 0
        # Reuse one environment and model for all grid points.
        with gp.Env(empty=True) as env:
            env.setParam("LogToConsole", 0)
            env.start()

            with gp.Model(env=env) as model:
                x_var = model.addVar(lb=0, ub=1)
                y_var = model.addVar(lb=0, ub=1)
                z_var = model.addVar(lb=-math.inf)

                x_fix = model.addConstr(x_var == 0)
                y_fix = model.addConstr(y_var == 0)

                for hull_ineq in hull_ineqs:
                    model.addConstr(
                        hull_ineq[0] * x_var
                        + hull_ineq[1] * y_var
                        + hull_ineq[2] * z_var
                        + hull_ineq[3]
                        <= 0
                    )

                model.setObjective(z_var, gp.GRB.MINIMIZE)

                for x0, y0, _ in tqdm(evaluation_points):
                    x_fix.RHS = (x0 - minx) / x_span
                    y_fix.RHS = (y0 - miny) / y_span
                    model.optimize()

                    if model.status != gp.GRB.Status.OPTIMAL:
                        raise RuntimeError(
                            f"Validation failed at ({x0}, {y0}): "
                            f"Gurobi status {model.status}"
                        )

                    # store obtained minimal z
                    # Undo the normalized affine coordinate transformation:
                    # xy = (x-minx)(y-miny) + miny(x-minx)
                    #      + minx(y-miny) + minx*miny.
                    z_manual = (
                        z_var.X * x_span * y_span
                        + miny * (x0 - minx)
                        + minx * (y0 - miny)
                        + minx * miny
                    )

                    # Evaluate every covering analytical cell.  Overlap is
                    # allowed on boundaries, but all resulting values must agree.
                    feasible_cell_counter = 0
                    has_undefined_cell = False
                    has_invalid_functional_value = False
                    z_list = []


                    for generators, cell_inequalities, functional in self.all_solutions:
                        feasible, msg = satisfies_all(
                            (x0, y0), cell_inequalities, tolerance=validation_tolerance
                        )

                        # if fixed point is within considered cell region then we can compute analytical z accordingly
                        if feasible:
                            feasible_cell_counter += 1
                            coordinates = {"x": x0, "y": y0}
                            substitutions = {
                                symbol: coordinates[symbol.name]
                                for symbol in functional.free_symbols
                                if symbol.name in coordinates
                            }
                            z_analytical = functional.subs(substitutions).evalf()
                            if z_analytical is sp.nan:
                                nan_counter += 1

                            if z_analytical.is_finite is not True or z_analytical.is_real is not True:
                                invalid_value_counter += 1
                                has_invalid_functional_value = True
                                continue

                            z_list.append(z_analytical)


                        elif msg == 'undefined':
                            has_undefined_cell = True

                    if has_invalid_functional_value:
                        # A valid value from another overlapping cell must not
                        # hide a singular or non-real functional evaluation.
                        undefined_points += 1
                        continue

                    if not z_list:
                        # No analytical value can mean either definite lack of
                        # cell coverage or an undecidable symbolic evaluation.
                        if feasible_cell_counter == 0 and not has_undefined_cell:
                            infeasible_points += 1
                        else:
                            undefined_points += 1
                        continue

                    if len(z_list) > 1:
                        # This diagnostic checks that alternative active sets
                        # define the same envelope value on their intersection.
                        cell_difference = max(z_list) - min(z_list)
                        has_multiple_valid_cells = True
                        largest_cell_difference = max(largest_cell_difference, cell_difference)
                    # Use the last valid value, not a potentially discarded NaN.
                    z_analytical = z_list[-1]
                    # sum up absolute differences to error
                    absolute_error = abs(z_manual - z_analytical)
                    error += absolute_error
                    maximum_absolute_error = max(maximum_absolute_error, absolute_error)
                    compared_points += 1
                    minimum_reference_value = min(minimum_reference_value, z_manual)
                    maximum_reference_value = max(maximum_reference_value, z_manual)


        print('Numbers of undefined and infeasible (but not undefined) points are: ', undefined_points, infeasible_points)
        print("Number of compared grid points is: ", compared_points)
        if compared_points > 0:
            average_absolute_error = error / compared_points
            reference_value_range = maximum_reference_value - minimum_reference_value
            print("Average absolute error for each compared grid point is: ", average_absolute_error)
            print("Maximum absolute error over compared grid points is: ", maximum_absolute_error)
            print("Reference value range for compared grid points is: ", reference_value_range)
            if reference_value_range > 0:
                print(
                    "Relative average absolute error for each compared grid point is: ",
                    average_absolute_error / reference_value_range,
                )
                print(
                    "Relative maximum absolute error over compared grid points is: ",
                    maximum_absolute_error / reference_value_range,
                )
            else:
                print("Relative average absolute error is undefined because the reference range is zero.")
        else:
            print("No evaluable grid points; average absolute error is undefined.")
        print("Number of nan functional values is: ", nan_counter)
        print("Number of non-finite or non-real functional values is: ", invalid_value_counter)
        if has_multiple_valid_cells:
            print("Largest difference between analytical cell values is: ", largest_cell_difference)
        else:
            print("No grid point with multiple valid cell values found.")


    def _two_elements_J(self):
        """Enumerate active sets ``J`` containing two generators."""
        pairs = self._candidate_generator_sets(2)

        all_solutions_two_elements_J = []
        for pair in pairs:
            number_of_vertices = sum(isinstance(el, Vertex) for el in pair)
            generators_without_pair = [el for el in self.generators if el not in pair]

            solutions = []
            if number_of_vertices == 1:
                solutions = self._solve_one_vertex_one_edge(pair, generators_without_pair)
            if number_of_vertices == 0:
                solutions = self._solve_two_edges(pair, generators_without_pair)

            all_solutions_two_elements_J += solutions

        all_solutions_two_elements_J = [solution for solution in all_solutions_two_elements_J if has_2d_intersection(self.polygon.vertex_sequence, solution[1])]

        print('all solutions stemming from Js with two elements:')
        for sol in all_solutions_two_elements_J:
            print(sol)
        print('\n')
        print(100 * '#')

        return all_solutions_two_elements_J


    def _solve_one_vertex_one_edge(self, pair, generators_without_pair):
        """Construct VertexEdge regions from feasible intervals in z."""
        v = next(g for g in pair if isinstance(g, Vertex))
        e = next(g for g in pair if isinstance(g, Edge))
        if vertex_lies_on_edge_line(v, e):
            return []

        vx, vy = sp.Rational(str(v.x)), sp.Rational(str(v.y))
        m, q, _, _ = edge_geometry(e)
        d = vy - q - m * vx
        if d == 0:
            return []

        x, y, z = sp.symbols("x y z", real=True)
        h = m * (x - vx) + vy - y
        numerator = x * (vy - q) - vx * (y - q)
        # Interpolate f at the vertex and the edge contact, with weight h/d.
        ordinate = m * numerator + q * h
        functional = sp.cancel((1 - h / d) * vx * vy + numerator * ordinate / (d * h))

        c = -4 * m * d
        b = (-z**2 + (2 * q + 4 * m * vx) * z - q**2 - 4 * m * vx * vy) / c
        a = z - m * b
        intervals = feasible_parameter_intervals(
            z, a, b, (e,), vertex_eta(v, a, b), generators_without_pair,
        )

        strip = [h > 0, h <= d] if d > 0 else [h >= d, h < 0]
        n = 2 * m * numerator + q * h
        return [(pair, strip + interval_bounds(interval, n, h, d > 0), functional)
                for interval in intervals]

    def _solve_two_edges(self, pair, generators_without_pair):
        """Construct TwoEdges regions separately for each KKT relation."""
        e1, e2 = pair
        m1, q1, _, _ = edge_geometry(e1)
        m2, q2, _, _ = edge_geometry(e2)
        x, y, b = sp.symbols("x y b", real=True)
        solutions = []

        for beta1, beta0 in edge_relations(m1, q1, m2, q2):
            a = beta1 * b + beta0
            contact = (a + m1 * b - q1) / (2 * m1)
            intervals = feasible_parameter_intervals(
                b, a, b, pair, -m1 * contact**2 - q1 * b, generators_without_pair,
            )
            if not intervals:
                continue

            x1 = (y + beta1 * x - q1) / (m1 + beta1)
            x2 = (y + beta1 * x - q2) / (m2 + beta1)
            b_star = (2 * m1 * x1 + q1 - beta0) / (m1 + beta1)
            a_star = beta1 * b_star + beta0
            functional = sp.simplify(a_star * x + b_star * y - m1 * x1**2 - q1 * b_star)
            delta = sp.expand(x2 - x1)
            offset = x - x1
            if delta == 0:
                continue
            for interval in intervals:
                bounds = interval_bounds(interval, b_star)
                for positive in (True, False):
                    sign = sp.Gt if positive else sp.Lt
                    order = sp.Ge if positive else sp.Le
                    orientation = sign(delta, 0)
                    if orientation is sp.false:
                        continue
                    cell = [order(offset, 0), order(delta, offset)]
                    if orientation is not sp.true:
                        cell.append(orientation)
                    solutions.append((pair, cell + bounds, functional))

        return solutions


    def _solve_three_vertices(self, triple, generators_without_triple):
        """Build an affine cell supported by three non-collinear vertices."""
        v1, v2, v3 = triple
        # todo
        # Potential future reduction: discard triples ruled out by convex
        # connections between their vertices before solving the KKT system.

        x_span = max(v1.x, v2.x, v3.x) - min(v1.x, v2.x, v3.x)
        y_span = max(v1.y, v2.y, v3.y) - min(v1.y, v2.y, v3.y)
        if x_span == 0 or y_span == 0:
            return []
        A = np.array([
            [(v1.x - min(v1.x, v2.x, v3.x)) / x_span,
             (v1.y - min(v1.y, v2.y, v3.y)) / y_span, 1],
            [(v2.x - min(v1.x, v2.x, v3.x)) / x_span,
             (v2.y - min(v1.y, v2.y, v3.y)) / y_span, 1],
            [(v3.x - min(v1.x, v2.x, v3.x)) / x_span,
             (v3.y - min(v1.y, v2.y, v3.y)) / y_span, 1],
            ])

        if abs(np.linalg.det(A)) <= DEGENERACY_TOL:
            # Collinear contacts span no two-dimensional cell.
            return []

        a, b, c = sp.symbols("a, b, c", real=True)

        eqs = [
            Eq(a * v1.x + b * v1.y + c, v1.x * v1.y),
            Eq(a * v2.x + b * v2.y + c, v2.x * v2.y),
            Eq(a * v3.x + b * v3.y + c, v3.x * v3.y)
        ]

        a, b, c = list(linsolve(eqs, (a, b, c)))[0]

        if not feasibility_outside_J_generators(v1, generators_without_triple, a, b):
            return []


        cell_ineq_coeffs = ConvexHull([(v1.x, v1.y), (v2.x, v2.y), (v3.x, v3.y)]).equations
        x, y = sp.symbols("x y", real=True)
        cell_inequalities = [row[0]*x + row[1]*y + row[2] <= 0 for row in cell_ineq_coeffs]

        functional = a * x + b * y + c
        solution = [(triple, cell_inequalities, functional)]

        return solution


    def _solve_two_vertices_one_edge(self, triple, generators_without_triple):
        """Find affine KKT supports touching two vertices and one edge."""
        v1, v2 = (el for el in triple if isinstance(el, Vertex))
        e = tuple(el for el in triple if isinstance(el, Edge))[0]


        if vertex_lies_on_edge_line(v1, e) or vertex_lies_on_edge_line(v2, e):
            return []

        C = 4 * e.m * (e.q + e.m * v2.x - v2.y)
        beta2 = -1 / C
        beta1 = (2 * e.q + 4 * e.m * v2.x) / C
        beta0 = -(4 * e.m * v2.x * v2.y + e.q ** 2) / C

        z = sp.symbols("z", real=True)

        b = beta2 * z ** 2 + beta1 * z + beta0
        a = z - e.m * b

        expr = sp.expand(
            v1.x * v1.y
            - a * v1.x
            - b * v1.y
            - v2.x * v2.y
            + a * v2.x
            + b * v2.y
        )

        poly = sp.Poly(sp.expand(expr), z)
        # The contact equations reduce to a univariate polynomial.  Only real
        # roots whose edge contact lies strictly inside the edge are admissible.
        roots = numerical_polynomial_roots(poly)

        sol = [
            float(sp.re(r))
            for r in roots
            if is_numerically_real(r)
        ]

        solutions = []
        for z in sol:
            b = beta2 * z ** 2 + beta1 * z + beta0
            a = z - e.m * b
            c = v1.x * v1.y - a * v1.x - b * v1.y

            active_point = get_active_point_from_generator(e, a, b)
            if not active_point_is_strictly_inside_edge(e, active_point[0]):
                continue

            if not feasibility_outside_J_generators(v1, generators_without_triple, a, b):
                continue

            x, y = sp.symbols("x y", real=True)
            inequalities = contact_triangle_inequalities([(v1.x, v1.y), (v2.x, v2.y), active_point])
            if inequalities:
                solutions.append((triple, inequalities, a * x + b * y + c))

        return solutions


    def _solve_one_vertex_two_edges(self, triple, generators_without_triple):
        """Find affine KKT supports touching one vertex and two edges."""
        v = tuple(el for el in triple if isinstance(el, Vertex))[0]
        e1, e2 = (el for el in triple if isinstance(el, Edge))

        if edge_geometry(e1)[:2] == edge_geometry(e2)[:2]:
            return []

        if vertex_lies_on_edge_line(v, e1) or vertex_lies_on_edge_line(v, e2):
            return []

        C = 4 * e1.m * (e1.q + e1.m * v.x - v.y)
        beta2 = -1 / C
        beta1 = (2 * e1.q + 4 * e1.m * v.x) / C
        beta0 = (4 * e1.m * v.x * v.y + e1.q * e1.q) / (-C)

        z = sp.symbols("z", real=True)

        b = beta2 * z ** 2 + beta1 * z + beta0
        a = z - e1.m * b

        expr = (
                v.x * v.y
                - a * v.x
                - b * v.y
                + (a + e2.m * b - e2.q) ** 2 / (4 * e2.m)
                + b * e2.q
        )
        poly = sp.Poly(sp.expand(expr), z)
        roots = numerical_polynomial_roots(poly)

        sol = [
            float(sp.re(r))
            for r in roots
            if is_numerically_real(r)
        ]

        solutions = []
        for z in sol:
            b = beta2 * z ** 2 + beta1 * z + beta0
            a = z - e1.m * b
            c = v.x * v.y - a * v.x - b * v.y

            if not active_point_is_strictly_inside_edge(e1, (a + e1.m * b - e1.q) / (2 * e1.m)):
                continue

            if not active_point_is_strictly_inside_edge(e2, (a + e2.m * b - e2.q) / (2 * e2.m)):
                continue

            if not feasibility_outside_J_generators(v, generators_without_triple, a, b):
                continue

            x, y = sp.symbols("x y", real=True)
            inequalities = contact_triangle_inequalities([
                (v.x, v.y),
                get_active_point_from_generator(e1, a, b),
                get_active_point_from_generator(e2, a, b),
            ])
            if inequalities:
                solutions.append((triple, inequalities, a * x + b * y + c))

        return solutions


    def _solve_three_edges(self, triple, generators_without_triple):
        """Find affine supports at three strictly interior edge contacts."""
        e1, e2, e3 = triple
        geometries = [edge_geometry(edge)[:2] for edge in triple]
        if len(set(geometries)) < 3:
            return []
        (m1, q1), (m2, q2), (m3, q3) = geometries

        x, y, b = sp.symbols("x y b", real=True)
        solutions = []
        for beta1, beta0 in edge_relations(m1, q1, m2, q2):
            a = beta1 * b + beta0
            x1 = (a + m1 * b - q1) / (2 * m1)
            x3 = (a + m3 * b - q3) / (2 * m3)
            poly = rational_polynomial(m3 * x3**2 + q3 * b - m1 * x1**2 - q1 * b, b)
            if poly.degree() <= 0:
                continue

            for root in numerical_polynomial_roots(poly):
                if not is_numerically_real(root):
                    continue
                b_star = float(sp.re(root))
                a_star = float((beta1 * sp.re(root) + beta0).evalf())
                contacts = [get_active_point_from_generator(edge, a_star, b_star) for edge in triple]
                if not all(active_point_is_strictly_inside_edge(edge, point[0])
                           for edge, point in zip(triple, contacts)):
                    continue
                if not feasibility_outside_J_generators(e1, generators_without_triple, a_star, b_star):
                    continue

                inequalities = contact_triangle_inequalities(contacts)
                if inequalities:
                    contact_x, contact_y = contacts[0]
                    c_star = contact_x * contact_y - a_star * contact_x - b_star * contact_y
                    solutions.append((triple, inequalities, a_star * x + b_star * y + c_star))

        return solutions


    def _three_elements_J(self):
        """Enumerate all four type combinations for active sets of size three."""
        triples = self._candidate_generator_sets(3)
        all_solutions_three_elements_J = []
        for triple in triples:
            number_of_vertices = sum(isinstance(el, Vertex) for el in triple)
            generators_without_triple = [el for el in self.generators if el not in triple]

            if number_of_vertices == 3:
                solutions = self._solve_three_vertices(triple, generators_without_triple)
            elif number_of_vertices == 2:
                solutions = self._solve_two_vertices_one_edge(triple, generators_without_triple)
            elif number_of_vertices == 1:
                solutions = self._solve_one_vertex_two_edges(triple, generators_without_triple)
            else:
                solutions = self._solve_three_edges(triple, generators_without_triple)

            all_solutions_three_elements_J += solutions

        # Keep only full-dimensional intersections with the original domain.
        all_solutions_three_elements_J = [solution for solution in all_solutions_three_elements_J if
                                        has_2d_intersection(self.polygon.vertex_sequence, solution[1])]

        print('all solutions stemming from Js with three elements:')
        for sol in all_solutions_three_elements_J:
            print(sol)
        print('\n')
        print(100*'#')

        return all_solutions_three_elements_J


    def _candidate_generator_sets(self, size):
        """Skip sets containing two lower edges or two upper edges."""
        lower_edges, upper_edges = set(), set()
        for edge in (g for g in self.generators if isinstance(g, Edge)):
            m, q, _, _ = edge_geometry(edge)
            residuals = [sp.Rational(str(v.y)) - m * sp.Rational(str(v.x)) - q
                         for v in self.polygon.vertices]
            if min(residuals) >= 0:
                lower_edges.add(edge)
            if max(residuals) <= 0:
                upper_edges.add(edge)

        for generators in combinations(self.generators, size):
            if size == 2 and all(isinstance(g, Vertex) for g in generators):
                continue
            if len(lower_edges.intersection(generators)) > 1:
                continue
            if len(upper_edges.intersection(generators)) > 1:
                continue
            yield generators

    def _determine_generators(self):
        """Return vertices and edges on which ``x*y`` is strictly convex.

        Along ``y=m*x+q``, the second derivative of ``x*y`` with respect to x
        equals ``2*m``.  Hence precisely the positive-slope edges are convex
        edge generators; vertical, horizontal, and negative-slope edges are not.
        """
        generators = list(self.polygon.vertices) + list(e for e in self.polygon.edges if e.m > 0)

        if self.polygon.is_ortho:
            pass
            # todo
            # A specialized generator reduction for orthogonal polygons can be
            # inserted here; the general enumeration remains correct without it.

        return generators



# Numerical tolerance for algebraic degeneracy checks.
DEGENERACY_TOL = 1e-12
# Relative endpoint exclusion for contacts obtained from multiple roots.
ACTIVE_POINT_REL_TOL = 1e-7
# Default absolute tolerance for evaluating already-normalized cell inequalities.
# Scale-sensitive KKT and geometry checks use ``scaled_tolerance`` instead.
FEAS_TOL = 1e-12
# Step size of the independent lifted-grid reference used by _validation().
VALIDATION_DISCRETIZATION = 0.1

# Polygon instances used by the validation suite.
VALIDATION_INSTANCES = {
    # Original examples from the module entry point.
    "original_convexified_staircase": ((0, 0), (2, 0), (2, 2), (1, 2), (0, 1)),
    "original_staircase": ((0, 0), (2, 0), (2, 2), (1, 2), (1, 1), (0, 1)),
    "original_eight_vertex_notch": ((0, 0), (3, 0), (4, 1), (3, 3), (2, 2), (1, 3), (0, 2), (1, 1)),
    "original_critical": ((1, 0), (4, 0), (5, 1), (6, 3), (5, 5), (3, 4), (2, 5), (1, 3), (0, 1)),
    "quadrilateral_base": ((0, 0), (2, 0), (3, 1), (1, 2)),
    "quadrilateral_reversed": ((1, 2), (3, 1), (2, 0), (0, 0)),
    "quadrilateral_rotated_start": ((3, 1), (1, 2), (0, 0), (2, 0)),
    "quadrilateral_split_edge": ((0, 0), (2, 0), (2.5, 0.5), (3, 1), (1, 2)),
    "quadrilateral_negative": ((-2, -1), (0, -1), (1, 0), (-1, 1)),
    "deep_u_notch": ((0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3)),
    "sloped_notch": ((0, 0), (3, 0), (3, 3), (2, 2), (1, 3), (0, 2)),
    "narrow_l": ((0, 0), (3, 0), (3, 0.2), (0.2, 0.2), (0.2, 2), (0, 2)),
    "small_scale": ((0, 0), (0.002, 0), (0.003, 0.001), (0.001, 0.002)),
    "large_scale": ((0, 0), (2000, 0), (3000, 1000), (1000, 2000)),
    "near_parallel_edges": ((0, 0), (4, 0), (6, 1), (5.9, 2), (2, 1.9), (0, 3)),
    "axis_aligned_mixed": ((0, 0), (4, 0), (4, 3), (3, 3), (3, 1), (1, 1), (1, 4), (0, 4)),
    # Small, visually distinctive examples useful for demonstrations.
    "demo_house": ((0, 0), (4, 0), (4, 3), (2, 5), (0, 3)),
    "demo_hexagon": ((0, 1), (1, 0), (3, 0), (4, 1), (3, 3), (1, 3)),
    "demo_arrow": ((0, 0), (4, 0), (4, 1.5), (2.5, 1.5), (4, 3), (0, 3), (1.5, 1.5), (0, 1.5)),
    "three_edge_branch": (
        (3.27943, 5.70233), (-1.25825, 3.59399), (-2.96916, 3.20979),
        (-1.95154, 1.29355), (-5.31055, -0.35844), (-0.58458, -6.66487),
        (1.61146, -2.04535),
    ),
    "one_vertex_two_edges": (
        (3.8571, 3.0023), (-0.4998, 3.4407), (-4.7796, 1.1793),
        (-1.2897, -3.0072), (0.6373, -6.69), (2.3745, -4.5562),
        (6.3981, -0.9325),
    ),
}



if __name__ == "__main__":

    validation_instance = "original_staircase"
    vertex_sequence = tuple(Vertex(*point) for point in VALIDATION_INSTANCES[validation_instance])

    polygon = Polygon(vertex_sequence)
    envelope_generator = EnvelopePolygonalDomain(polygon)

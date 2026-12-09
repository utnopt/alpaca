"""KKT-based convex envelope of ``f(x, y) = x*y`` over a simple polygon.

Companion to *On convex envelopes of bilinear terms over polygonal domains*.
`EnvelopePolygonalDomain` implements the overall KKT algorithm in the
bilinear case. `_three_elements_J`, `_solve_one_vertex_one_edge`, and
`_solve_two_edges` implement ThreeGenerators, VertexEdge, and TwoEdges
from the appendix. The pair routines share the interval computation in
`feasible_parameter_intervals`.
"""

from dataclasses import dataclass, field
import math
import textwrap
from itertools import combinations
import shapely.geometry as sg

from sympy import Eq, Ge, Gt, linsolve
import numpy as np
from scipy.spatial import ConvexHull

import sympy as sp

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
    import matplotlib.pyplot as plt
    from matplotlib.path import Path
    from matplotlib.patches import Polygon as PolygonPatch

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
    edge contact in the paper.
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
    """Return a tolerance for floating-point geometry and plotting."""
    scale = max((abs(float(value)) for value in values), default=0.0)
    return max(relative * scale, 64 * np.finfo(float).eps * max(1.0, scale))


def roundoff_tolerance(*values):
    """Return an allowance for floating-point evaluation roundoff only."""
    scale = max((abs(float(value)) for value in values), default=0.0)
    return 64 * np.finfo(float).eps * max(1.0, scale)


def active_point_is_strictly_inside_edge(edge, x_coordinate):
    # Endpoint contacts are represented by vertex generators. Allow for
    # roundoff in the contact coordinate before treating it as interior.
    edge_length_x = edge.v2.x - edge.v1.x
    tolerance = max(
        ACTIVE_POINT_REL_TOL * edge_length_x,
        roundoff_tolerance(edge.v1.x, edge.v2.x, x_coordinate),
    )
    return edge.v1.x + tolerance < x_coordinate < edge.v2.x - tolerance


def real_polynomial_roots(expression, parameter):
    """Isolate distinct real roots before evaluating the contact coordinates."""
    poly = rational_polynomial(expression, parameter)
    if poly.degree() <= 0:
        return []
    return [root.evalf(35) for root, _ in poly.real_roots(multiple=False, radicals=False)]


def feasibility_outside_J_generators(generator_in_J, generators_outside_J, a, b):
    """Check the inactive-generator inequalities for a candidate KKT solution.

    All generators in ``J`` have the same eta value.  It therefore suffices to
    compare one active generator with every generator outside ``J``.
    """
    def contact(generator):
        if isinstance(generator, Vertex):
            return vertex_coordinates(generator)
        edge_x, m, q, left, right = edge_contact(generator, a, b)
        edge_x = min(max(edge_x, left), right)
        return edge_x, m * edge_x + q

    x_k, y_k = contact(generator_in_J)
    x_term = y_k - a
    y_term = x_k - b

    for generator_outside_J in generators_outside_J:
        x_r, y_r = contact(generator_outside_J)
        dx, dy = x_r - x_k, y_r - y_k
        # Expand eta_r - eta_k around the active contact. These terms are
        # invariant under translation of the polygon and supporting plane.
        terms = (dx * x_term, dy * y_term, dx * dy)
        tolerance = DEGENERACY_TOL * max(map(abs, terms))
        if sum(terms) < -tolerance:
            return False

    return True


def satisfies_all(point, inequalities, tolerance=None):
    """Evaluate all cell inequalities at a point with feasibility tolerance.

    Closed bounds allow a tolerance. Strict bounds keep their open endpoints.
    Returns ``(False, 'undefined')`` for a denominator near zero, and
    ``(False, 'violation')`` for an ordinary failed bound.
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

        # Preserve strict bounds, in particular the pole of a VertexEdge formula.
        bound_tolerance = 0 if ineq.rel_op in ("<", ">") else (
            -tolerance if isinstance(ineq, Ge) else tolerance
        )
        if not ineq.func((ineq.lhs - ineq.rhs).subs(substitutions), bound_tolerance):
            return False, 'violation'


    return True, None


def vertex_coordinates(vertex):
    return sp.Rational(str(vertex.x)), sp.Rational(str(vertex.y))


def edge_geometry(edge):
    """Use exact decimal coordinates when forming KKT polynomials."""
    x1, y1 = vertex_coordinates(edge.v1)
    x2, y2 = vertex_coordinates(edge.v2)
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
    vx, vy = vertex_coordinates(vertex)
    return vx * vy - a * vx - b * vy


def vertex_edge_parameter(vertex, m, q, z):
    """Return b(z) for eta_v = eta_e with z = a + m*b."""
    vx, vy = vertex_coordinates(vertex)
    denominator = 4 * m * (q + m * vx - vy)
    return (-z**2 + (2 * q + 4 * m * vx) * z - q**2 - 4 * m * vx * vy) / denominator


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
    x_scaled, y_scaled = [
        (symbol - sp.Rational(str(offset))) / sp.Rational(str(width))
        for symbol, offset, width in zip((x, y), origin, span)
    ]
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
    area_tolerance = DEGENERACY_TOL * polygon.area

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
    m, q, _, _ = edge_geometry(edge)
    x, y = vertex_coordinates(vertex)
    return m * x + q == y


@dataclass(frozen=True)
class Polygon:
    """Polygon boundary data; ``vertex_sequence`` preserves cyclic adjacency."""
    vertex_sequence: tuple[Vertex, ...]
    vertices: frozenset[Vertex] = field(init=False)
    edges: frozenset[Edge] = field(init=False)
    is_ortho: bool = field(init=False)


    def __post_init__(self):
        vertices = frozenset(self.vertex_sequence)
        if len(vertices) < 3 or len(vertices) != len(self.vertex_sequence):
            raise ValueError("Expected at least three distinct vertices in boundary order.")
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


@dataclass(frozen=True)
class ValidationResult:
    """Errors in coordinates normalized to the polygon's bounding box."""
    points: int
    uncovered: int
    max_above_reference: float
    max_below_reference: float
    max_overlap_difference: float
    reference_error_bound: float


class EnvelopePolygonalDomain:
    """Enumerate KKT regions and formulas for a simple, possibly concave polygon.

    Supply distinct vertices in boundary order, without repeating the first
    vertex. Each entry in `all_solutions` is `(J, inequalities, formula)`.
    The region is the intersection of the polygon with those SymPy inequalities
    in the real symbols `x` and `y`. The two orientations of a TwoEdges region
    are stored separately. Only regions with positive area are kept; boundary
    values can be evaluated by continuous extension with `evaluate`.

    Decimal coordinates are used to form the KKT polynomials. Root evaluation
    and geometric clipping use finite precision.
    """

    def __init__(self, polygon: Polygon):
        self.polygon = polygon
        self._geometry = ShapelyPolygon([(v.x, v.y) for v in polygon.vertex_sequence])
        if not self._geometry.is_valid or self._geometry.area <= 0:
            raise ValueError("Expected a simple polygon with positive area.")
        self.generators = self._determine_generators()
        self.all_solutions = self._two_elements_J() + self._three_elements_J()

    def plot(self):
        """Show the regions, grouped by their envelope formula."""
        for functional, cell_inequality_sets in group_cells_by_functional(self.all_solutions):
            plot_cell(cell_inequality_sets, self.polygon, functional)

    def evaluate(self, x_coordinate, y_coordinate):
        """Evaluate the envelope at a point of the polygon, including its boundary."""
        if not self._geometry.covers(sg.Point(float(x_coordinate), float(y_coordinate))):
            raise ValueError("The evaluation point is outside the polygon.")
        point = vertex_coordinates(Vertex(x_coordinate, y_coordinate))
        x, y = sp.symbols("x y", real=True)
        for generators, inequalities, formula in self.all_solutions:
            # The continuous extension uses closures of the full-dimensional regions.
            closed = [relation.weak for relation in inequalities]
            if satisfies_all(point, closed)[0]:
                if len(generators) == 2:
                    for generator in generators:
                        if isinstance(generator, Vertex) and point == vertex_coordinates(generator):
                            return float(point[0] * point[1])
                value = formula.subs({x: point[0], y: point[1]}, simultaneous=True)
                if value.is_finite and value.is_real:
                    return float(value)
        raise ValueError("No KKT region covers the evaluation point.")

    def validate(self, resolution=20):
        """Compare all covering formulas on an interior grid with a sampled hull.

        Both the interior grid and the edge sampling use `resolution` steps
        in the normalized domain. The lower surface of the lifted boundary
        samples gives an upper bound on the envelope, up to numerical error.
        The report measures missing coverage and disagreements independently.
        """
        if resolution < 2:
            raise ValueError("Validation resolution must be at least two.")
        vertices = np.array([(v.x, v.y) for v in self.polygon.vertex_sequence], dtype=float)
        origin = vertices.min(axis=0)
        span = vertices.max(axis=0) - origin
        boundary = (vertices - origin) / span
        polygon = ShapelyPolygon(boundary)
        grid = np.arange(1, resolution) / resolution
        points = np.array([(u, v) for u in grid for v in grid if polygon.contains(sg.Point(u, v))])
        if not len(points):
            raise ValueError("Increase validation resolution to sample the polygon interior.")

        fractions = np.arange(resolution)[:, None] / resolution
        samples = np.concatenate([
            start + fractions * (end - start)
            for start, end in zip(boundary, np.roll(boundary, -1, axis=0))
        ])
        facets = ConvexHull(np.column_stack((samples, samples.prod(axis=1)))).equations
        lower = facets[facets[:, 2] < -1e-12]
        reference = np.max(-(points @ lower[:, :2].T + lower[:, 3]) / lower[:, 2], axis=1)

        x, y = sp.symbols("x y", real=True)
        ox, oy = map(lambda value: sp.Rational(str(value)), origin)
        sx, sy = map(lambda value: sp.Rational(str(value)), span)
        local_coordinates = {x: ox + sx * x, y: oy + sy * y}
        affine = ox * oy + oy * sx * x + ox * sy * y
        lowest = np.full(len(points), np.inf)
        highest = np.full(len(points), -np.inf)
        for _, inequalities, formula in self.all_solutions:
            covered = np.ones(len(points), dtype=bool)
            for relation in inequalities:
                residual = relation.lhs - relation.rhs
                if isinstance(relation, (Ge, Gt)):
                    residual = -residual
                local = sp.Poly(residual.subs(local_coordinates, simultaneous=True), x, y)
                a, b, c = (float(local.coeff_monomial(term)) for term in (x, y, 1))
                covered &= points @ (a, b) + c <= FEAS_TOL * max(abs(a), abs(b))
            if not np.any(covered):
                continue
            local_formula = (formula.subs(local_coordinates, simultaneous=True) - affine) / (sx * sy)
            evaluate = sp.lambdify((x, y), sp.cancel(local_formula), "numpy")
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.broadcast_to(evaluate(*points[covered].T), (np.count_nonzero(covered),))
            # Interior samples should be finite in every covering region.
            if not np.all(np.isfinite(values)):
                raise ValueError("A KKT formula is undefined at an interior validation point.")
            lowest[covered] = np.minimum(lowest[covered], values)
            highest[covered] = np.maximum(highest[covered], values)

        covered = np.isfinite(lowest)
        return ValidationResult(
            points=len(points),
            uncovered=int(np.count_nonzero(~covered)),
            max_above_reference=float(np.max((highest - reference)[covered], initial=0)),
            max_below_reference=float(np.max((reference - lowest)[covered], initial=0)),
            max_overlap_difference=float(np.max((highest - lowest)[covered], initial=0)),
            # Linear interpolation of xy on an edge subsegment overestimates
            # by at most |delta_x * delta_y| / 4 in normalized coordinates.
            reference_error_bound=1 / (4 * resolution**2),
        )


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

        return all_solutions_two_elements_J


    def _solve_one_vertex_one_edge(self, pair, generators_without_pair):
        """Construct VertexEdge regions from feasible intervals in z."""
        v = next(g for g in pair if isinstance(g, Vertex))
        e = next(g for g in pair if isinstance(g, Edge))
        if vertex_lies_on_edge_line(v, e):
            return []

        vx, vy = vertex_coordinates(v)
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

        b = vertex_edge_parameter(v, m, q, z)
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


    def _solve_three_vertices(self, triple, outside):
        """Build the affine support interpolating three non-collinear vertices."""
        contacts = [vertex_coordinates(vertex) for vertex in triple]
        inequalities = contact_triangle_inequalities(contacts)
        if not inequalities:
            return []
        a, b, c = sp.symbols("a b c", real=True)
        equations = [Eq(a * vx + b * vy + c, vx * vy) for vx, vy in contacts]
        a, b, c = next(iter(linsolve(equations, (a, b, c))))
        if not feasibility_outside_J_generators(triple[0], outside, a, b):
            return []
        x, y = sp.symbols("x y", real=True)
        return [(triple, inequalities, a * x + b * y + c)]

    def _solve_two_vertices_one_edge(self, triple, outside):
        """Solve eta_v1 = eta_v2 after imposing eta_v2 = eta_e."""
        v1, v2 = (g for g in triple if isinstance(g, Vertex))
        edge = next(g for g in triple if isinstance(g, Edge))
        if vertex_lies_on_edge_line(v1, edge) or vertex_lies_on_edge_line(v2, edge):
            return []

        m, q, _, _ = edge_geometry(edge)
        x, y, z = sp.symbols("x y z", real=True)
        b_of_z = vertex_edge_parameter(v2, m, q, z)
        a_of_z = z - m * b_of_z
        equality = vertex_eta(v1, a_of_z, b_of_z) - vertex_eta(v2, a_of_z, b_of_z)

        solutions = []
        for root in real_polynomial_roots(equality, z):
            b = b_of_z.subs(z, root)
            a = root - m * b
            edge_x = (root - q) / (2 * m)
            if not active_point_is_strictly_inside_edge(edge, edge_x):
                continue
            if not feasibility_outside_J_generators(v1, outside, a, b):
                continue
            contacts = [vertex_coordinates(v1), vertex_coordinates(v2), (edge_x, m * edge_x + q)]
            inequalities = contact_triangle_inequalities(contacts)
            if inequalities:
                solutions.append((triple, inequalities, a * x + b * y + vertex_eta(v1, a, b)))
        return solutions

    def _solve_one_vertex_two_edges(self, triple, outside):
        """Solve eta_v = eta_e2 after imposing eta_v = eta_e1."""
        vertex = next(g for g in triple if isinstance(g, Vertex))
        e1, e2 = (g for g in triple if isinstance(g, Edge))
        m1, q1, _, _ = edge_geometry(e1)
        m2, q2, _, _ = edge_geometry(e2)
        if (m1, q1) == (m2, q2):
            return []
        if vertex_lies_on_edge_line(vertex, e1) or vertex_lies_on_edge_line(vertex, e2):
            return []

        x, y, z = sp.symbols("x y z", real=True)
        b_of_z = vertex_edge_parameter(vertex, m1, q1, z)
        a_of_z = z - m1 * b_of_z
        edge_x2 = (a_of_z + m2 * b_of_z - q2) / (2 * m2)
        equality = vertex_eta(vertex, a_of_z, b_of_z) + m2 * edge_x2**2 + q2 * b_of_z

        solutions = []
        for root in real_polynomial_roots(equality, z):
            b = b_of_z.subs(z, root)
            a = root - m1 * b
            x1, x2 = (root - q1) / (2 * m1), edge_x2.subs(z, root)
            if not active_point_is_strictly_inside_edge(e1, x1):
                continue
            if not active_point_is_strictly_inside_edge(e2, x2):
                continue
            if not feasibility_outside_J_generators(vertex, outside, a, b):
                continue
            contacts = [vertex_coordinates(vertex), (x1, m1 * x1 + q1), (x2, m2 * x2 + q2)]
            inequalities = contact_triangle_inequalities(contacts)
            if inequalities:
                solutions.append((triple, inequalities, a * x + b * y + vertex_eta(vertex, a, b)))
        return solutions

    def _solve_three_edges(self, triple, outside):
        """Solve eta_e1 = eta_e3 on each branch of eta_e1 = eta_e2."""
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
            equality = m3 * x3**2 + q3 * b - m1 * x1**2 - q1 * b
            for b_star in real_polynomial_roots(equality, b):
                a_star = (beta1 * b_star + beta0).evalf(35)
                contacts = []
                for m, q in geometries:
                    edge_x = (a_star + m * b_star - q) / (2 * m)
                    contacts.append((edge_x, m * edge_x + q))
                if not all(active_point_is_strictly_inside_edge(edge, point[0])
                           for edge, point in zip(triple, contacts)):
                    continue
                if not feasibility_outside_J_generators(triple[0], outside, a_star, b_star):
                    continue
                inequalities = contact_triangle_inequalities(contacts)
                if inequalities:
                    contact_x = contacts[0][0]
                    c_star = -m1 * contact_x**2 - q1 * b_star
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
        vertices = self.polygon.vertex_sequence
        edges = [Edge(start, end) for start, end in zip(vertices, vertices[1:] + vertices[:1])]
        return [*vertices, *(edge for edge in edges if edge.m > 0)]



# Numerical tolerance for algebraic degeneracy checks.
DEGENERACY_TOL = 1e-12
# Relative endpoint exclusion for contacts obtained from multiple roots.
ACTIVE_POINT_REL_TOL = 1e-7
# Default tolerance for closed cell inequalities.
FEAS_TOL = 1e-12
# Step size of the independent lifted-grid reference used by _validation().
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
    # The paper's figure "Examples of necessary generator triples".
    "paper_one_vertex_two_edges": (
        (-0.9, 1.1), (-0.1, 1.9), (0, 2.5), (0.3, 1.5), (2.3, 1.5),
        (1.9, -0.1), (1.1, -0.9), (0.7, -0.5), (0.3, -0.5), (-1.3, -0.5),
    ),
    "paper_two_vertices_one_edge": (
        (-0.5, 1.5), (-0.25, 0.5), (0, 2.5), (0.3, 1.5), (2.3, 1.5),
        (1.9, -0.1), (1.1, -0.9), (0.7, -0.5), (0.3, -0.5), (-1.3, -0.5),
    ),
    "paper_three_edges": (
        (-0.9, 1.1), (-0.1, 1.9), (-0.1, 2.1), (0.1, 2.9), (0.3, 1.5),
        (2.3, 1.5), (1.9, -0.1), (1.1, -0.9), (0.7, -0.5), (0.3, -0.5), (-1.3, -0.5),
    ),
}



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instance", nargs="?", choices=VALIDATION_INSTANCES, default="original_staircase")
    parser.add_argument("--resolution", type=int, default=20, help="steps per axis and per edge")
    parser.add_argument("--plot", action="store_true", help="show the KKT regions")
    args = parser.parse_args()
    polygon = Polygon(tuple(Vertex(*point) for point in VALIDATION_INSTANCES[args.instance]))
    envelope = EnvelopePolygonalDomain(polygon)
    print(f"{args.instance}: {len(envelope.all_solutions)} regions")
    print(envelope.validate(resolution=args.resolution))
    if args.plot:
        envelope.plot()

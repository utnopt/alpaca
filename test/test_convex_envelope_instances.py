"""Sample coverage and envelope values on the representative polygon suite."""

import unittest

from alpaca.locatelli import convex_envelope_polygonal_domain as domain


class TestValidationInstances(unittest.TestCase):
    def test_all_validation_instances(self):
        generator_types = set()
        for name, coordinates in domain.VALIDATION_INSTANCES.items():
            with self.subTest(instance=name):
                polygon = domain.Polygon(tuple(domain.Vertex(*point) for point in coordinates))
                envelope = domain.EnvelopePolygonalDomain(polygon)
                result = envelope.validate()
                self.assertGreater(result.points, 0)
                self.assertEqual(result.uncovered, 0)
                self.assertLessEqual(result.max_above_reference, 1e-8)
                self.assertLessEqual(result.max_below_reference, result.reference_error_bound + 1e-8)
                self.assertLessEqual(result.max_overlap_difference, 1e-8)
                generator_types.update(
                    (len(generators), sum(isinstance(g, domain.Vertex) for g in generators))
                    for generators, _, _ in envelope.all_solutions
                )
        self.assertEqual(generator_types, {(2, 1), (2, 0), (3, 3), (3, 2), (3, 1), (3, 0)})


if __name__ == "__main__":
    unittest.main()

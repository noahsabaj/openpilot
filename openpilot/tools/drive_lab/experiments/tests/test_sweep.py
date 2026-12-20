import unittest

from experiments.sweep import batches


class Partition(unittest.TestCase):
    def test_complete_and_disjoint(self):
        for n in (1, 21, 25, 28, 140):
            for size in (1, 5, 8, 19):
                for j in (1, 2):
                    groups = batches(list(range(n)), size, j)
                    ids = [v for chunks in groups for g in chunks for v in g]
                    self.assertEqual(sorted(ids), list(range(n)))
                    self.assertTrue(all(len(g) <= size for chunks in groups for g in chunks))

    def test_failures(self):
        for limit, workers in ((0, 1), (-3, 1), (5, 3), (4, 0)):
            with self.assertRaises(ValueError):
                batches(list(range(10)), limit, workers)


if __name__ == "__main__":
    unittest.main()

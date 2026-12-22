import unittest

from search import requested_labels


class SearchTest(unittest.TestCase):
    labels = ["chair", "bus", "person", "hot dog", "dog", "dining table", "car", "couch"]

    def test_requests(self):
        for query, expected in [
            ("Please find the chairs!", ["chair"]),
            ("Show me the people and buses", ["person", "bus"]),
            ("Tables, dining tables, and a sofa", ["dining table", "couch"]),
            ("HOT DOGS", ["hot dog"]),
            ("A hot dog and two dogs", ["hot dog", "dog"]),
            ("carpet", []),
            ("", []),
        ]:
            with self.subTest(query=query):
                self.assertEqual(requested_labels(query, self.labels), expected)

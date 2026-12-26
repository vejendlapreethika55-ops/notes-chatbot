import unittest

import numpy as np

from rag import chunk_text, search


class TestRag(unittest.TestCase):
    def test_chunks_overlap(self):
        chunks = chunk_text(" ".join(map(str, range(100))), size=40, overlap=10)
        self.assertEqual(chunks[0].split()[-10:], chunks[1].split()[:10])
        self.assertEqual(chunks[-1].split()[-1], "99")

    def test_empty_text(self):
        self.assertEqual(chunk_text(""), [])

    def test_search_picks_closest(self):
        chunks = [{"text": "a"}, {"text": "b"}]
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
        result = search("q", chunks, vectors, lambda _: np.array([[0.0, 1.0]]), k=1)
        self.assertEqual(result[0][1]["text"], "b")


if __name__ == "__main__":
    unittest.main()

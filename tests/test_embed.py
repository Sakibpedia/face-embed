import numpy as np

from face_embed.embed import EmbeddingStore, cosine_matrix, l2_normalize

def test_normalize_unit_length():
    v = l2_normalize(np.array([3.0, 4.0]))
    np.testing.assert_allclose(np.linalg.norm(v), 1.0)

def test_cosine_identical_is_one():
    a = np.array([[1.0, 0.0]])
    np.testing.assert_allclose(cosine_matrix(a, a), [[1.0]])

def test_nearest(tmp_path):
    store = EmbeddingStore()
    store.add("alice", np.array([1.0, 0.0]))
    store.add("bob", np.array([0.0, 1.0]))
    assert store.nearest(np.array([0.9, 0.1]))[0][0] == "alice"
    store.save(tmp_path / "store.npz")
    assert EmbeddingStore.load(tmp_path / "store.npz").ids == ["alice", "bob"]

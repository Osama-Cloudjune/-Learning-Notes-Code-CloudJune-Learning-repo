# Vector Database: Code Implementation (Python)

Saare blocks ko isi order mein ek hi file (`vectordb.py`) mein paste karke chalao.

```bash
pip install numpy faiss-cpu
```

## 1. Setup: toy data aur distance

```python
import heapq
import numpy as np

items = {
    "onion":    [0.9, 0.1, 0.0, 0.9, 0.1],
    "tomato":   [0.8, 0.2, 0.0, 0.8, 0.2],
    "dhaniya":  [0.7, 0.1, 0.0, 0.9, 0.0],
    "nimbu":    [0.1, 0.8, 0.1, 0.7, 0.3],
    "banana":   [0.1, 0.9, 0.1, 0.1, 0.9],
    "protein":  [0.0, 0.1, 0.9, 0.1, 0.7],
    "creatine": [0.0, 0.0, 0.95, 0.0, 0.1],
    "bcaa":     [0.0, 0.0, 0.92, 0.0, 0.1],
}
names = list(items)
X = np.array(list(items.values()), dtype="float32")

def sq_l2(data, q):
    """Har row ka q se squared Euclidean distance."""
    return ((data - q) ** 2).sum(axis=1)

def cosine(data, q):
    return data @ q / (np.linalg.norm(data, axis=1) * np.linalg.norm(q))
```

## 2. Brute force (exact search)

```python
def brute_force(data, q, k=3):
    d = sq_l2(data, q)
    idx = np.argsort(d)[:k]
    return idx, d[idx]

idx, _ = brute_force(X, X[names.index("onion")])
print("Brute force:", [names[i] for i in idx])
print("Cosine:", [names[i] for i in np.argsort(-cosine(X, X[0]))[:3]])
```

## 3. K-Means (IVF aur PQ dono mein kaam aata hai)

```python
def kmeans(data, k, iters=20, seed=0):
    rng = np.random.default_rng(seed)
    centroids = data[rng.choice(len(data), k, replace=False)].copy()
    for _ in range(iters):
        labels = assign(data, centroids)
        for c in range(k):
            members = data[labels == c]
            if len(members):               # khaali cluster ko waise hi chhodo
                centroids[c] = members.mean(axis=0)
    return centroids, assign(data, centroids)

def assign(data, centroids):
    # ||x-c||^2 = ||x||^2 - 2x.c + ||c||^2  (kam memory lagti hai)
    d = (data**2).sum(1)[:, None] - 2 * data @ centroids.T + (centroids**2).sum(1)
    return d.argmin(axis=1)
```

## 4. IVF

```python
class IVF:
    def __init__(self, data, n_clusters):
        self.data = data
        self.centroids, labels = kmeans(data, n_clusters)
        self.lists = [np.where(labels == c)[0] for c in range(n_clusters)]

    def search(self, q, k=3, nprobe=1):
        near = np.argsort(sq_l2(self.centroids, q))[:nprobe]
        cand = np.concatenate([self.lists[c] for c in near])
        d = sq_l2(self.data[cand], q)
        order = np.argsort(d)[:k]
        return cand[order], d[order]

ivf = IVF(X, n_clusters=3)
idx, _ = ivf.search(X[0])
print("IVF:", [names[i] for i in idx])
```

## 5. KD-Tree

```python
class Node:
    def __init__(self, point, label, axis, left, right):
        self.point, self.label, self.axis = point, label, axis
        self.left, self.right = left, right

def build(points, depth=0):
    if not points:
        return None
    axis = depth % len(points[0][1])
    points = sorted(points, key=lambda p: p[1][axis])
    m = len(points) // 2
    label, point = points[m]
    return Node(point, label, axis,
                build(points[:m], depth + 1),
                build(points[m + 1:], depth + 1))

def knn(node, q, k, heap):
    if node is None:
        return
    d = sum((a - b) ** 2 for a, b in zip(node.point, q))
    heapq.heappush(heap, (-d, node.label))     # max-heap: sabse door upar
    if len(heap) > k:
        heapq.heappop(heap)
    diff = q[node.axis] - node.point[node.axis]
    near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
    knn(near, q, k, heap)
    if len(heap) < k or diff ** 2 <= -heap[0][0]:   # warna prune
        knn(far, q, k, heap)

coords = [(2,7),(3,16),(4,4),(5,11),(7,14),(9,4),(10,19),(11,3),
          (12,13),(19,10),(14,15),(15,3),(17,11),(18,5),(19,9)]
tree = build(list(zip("ABCDEFGHIJKLMNO", coords)))
heap = []
knn(tree, (13, 8), 3, heap)
print("KD-Tree:", [(l, round((-d) ** 0.5, 2)) for d, l in sorted(heap, reverse=True)])
```

H aur L ka distance barabar (5.39) hai, to 3rd jagah par dono mein se koi ek aa sakta hai.

## 6. Product Quantization

```python
class PQ:
    def __init__(self, data, m=4, k=256):
        assert data.shape[1] % m == 0 and k <= 256 and len(data) >= k
        self.m, self.sub = m, data.shape[1] // m
        self.books = [kmeans(part, k, iters=10)[0] for part in np.split(data, m, axis=1)]
        self.codes = self.encode(data)

    def encode(self, data):
        parts = np.split(data, self.m, axis=1)
        return np.stack([assign(p, b) for p, b in zip(parts, self.books)], axis=1).astype("uint8")

    def distances(self, q, ids=None):
        codes = self.codes if ids is None else self.codes[ids]
        tables = [sq_l2(b, part) for b, part in zip(self.books, np.split(q, self.m))]
        return sum(tables[i][codes[:, i]] for i in range(self.m))
```

## 7. IVF-PQ + re-ranking

Ye simplified version hai: PQ seedhe vectors par hai. Faiss jaisi libraries aam taur par residual (vector − centroid) ko encode karti hain.

```python
class IVFPQ:
    def __init__(self, data, n_clusters=50, m=4):
        self.ivf = IVF(data, n_clusters)
        self.pq = PQ(data, m=m)

    def search(self, q, k=10, nprobe=5, rerank=100):
        near = np.argsort(sq_l2(self.ivf.centroids, q))[:nprobe]
        cand = np.concatenate([self.ivf.lists[c] for c in near])
        short = cand[np.argsort(self.pq.distances(q, cand))[:rerank]]
        d = sq_l2(self.ivf.data[short], q)     # asli vectors se re-rank
        order = np.argsort(d)[:k]
        return short[order], d[order]
```

## 8. HNSW (Faiss se)

HNSW scratch se likhna lamba hai, isliye library use karte hain.

```python
import faiss

rng = np.random.default_rng(42)
centers = rng.normal(size=(50, 32)) * 4
def sample(n):
    return (centers[rng.integers(0, 50, n)] + rng.normal(size=(n, 32))).astype("float32")
data, queries = sample(10000), sample(100)

hnsw = faiss.IndexHNSWFlat(32, 16)     # dim, M
hnsw.hnsw.efConstruction = 100
hnsw.add(data)
hnsw.hnsw.efSearch = 64
```

## 9. Benchmark: Recall@10

```python
truth = [set(brute_force(data, q, 10)[0]) for q in queries]

def recall(results):
    return np.mean([len(t & set(r)) / 10 for t, r in zip(truth, results)])

big_ivf = IVF(data, 50)
ivfpq = IVFPQ(data)
for nprobe in (1, 5, 10):
    print(f"IVF    nprobe={nprobe}: {recall([big_ivf.search(q, 10, nprobe)[0] for q in queries]):.3f}")
    print(f"IVF-PQ nprobe={nprobe}: {recall([ivfpq.search(q, 10, nprobe)[0] for q in queries]):.3f}")
print(f"HNSW: {recall(hnsw.search(queries, 10)[1]):.3f}")
```

## 10. Mini Vector DB (ID + vector + metadata)

```python
class MiniVectorDB:
    def __init__(self):
        self.ids, self.vectors, self.meta = [], [], []

    def add(self, id, vector, metadata=None):
        self.ids.append(id)
        self.vectors.append(vector)
        self.meta.append(metadata or {})

    def search(self, q, k=3, where=lambda m: True):
        keep = [i for i, m in enumerate(self.meta) if where(m)]
        if not keep:
            return []
        data = np.array([self.vectors[i] for i in keep], dtype="float32")
        idx, d = brute_force(data, np.array(q, dtype="float32"), k)
        return [(self.ids[keep[i]], float(dist)) for i, dist in zip(idx, d)]

db = MiniVectorDB()
db.add("product_456", [0.98, 0.23, -0.11], {"name": "Red Running Shoes", "price": 89.99})
db.add("product_789", [0.10, 0.90, 0.30], {"name": "Blue Shirt", "price": 25.0})
print(db.search([0.9, 0.2, 0.0], where=lambda m: m["price"] < 100))
```
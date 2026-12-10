import { VectorIndex } from '@jackjackstudios/ambiance-vector';

// Tiny illustrative inputs. In a real application, use the same encoder for documents and queries.
const index = new VectorIndex({ dimensions: 4, model: 'demo-v1' });
index.add('pear', [0.93, 0.1, 0.15, 0.05]);
index.add('peach', [0.86, 0.23, 0.21, 0.06]);
index.add('bicycle', [0.02, 0.04, 0.13, 0.98]);

const bytes = index.toBytes();
const restored = VectorIndex.fromBytes(bytes, { expectedModel: 'demo-v1' });
console.log(restored.search([1, 0, 0, 0], { limit: 2 }));

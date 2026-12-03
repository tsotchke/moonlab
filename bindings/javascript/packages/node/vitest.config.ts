import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    globals: true,
    environment: 'node',
    // Native N-API addon links libopenblas/libgomp; isolate test files in
    // forked processes rather than Node worker_threads to avoid OpenBLAS/OpenMP
    // pthread teardown deadlocks on Linux.
    pool: 'forks',
    include: ['src/**/*.test.ts'],
    testTimeout: 60000,
    hookTimeout: 30000,
  },
});

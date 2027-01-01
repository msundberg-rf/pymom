# One BLAS thread per process: many test processes run at once.
check:
	OPENBLAS_NUM_THREADS=1 uv run --extra viewer pytest -n auto

# slow comparisons with many digits
slow-refs:
	PYMOM_SLOW_TAIL_REFS=1 uv run pytest -n auto tests/rung4/test_tail.py tests/rung5 tests/rung6

# about 11 h of processor time
benchmark-300:
	PYMOM_BENCHMARK_300=1 uv run pytest -n 0 tests/rung6/test_benchmark.py -k lpatch_300

.PHONY: check slow-refs benchmark-300

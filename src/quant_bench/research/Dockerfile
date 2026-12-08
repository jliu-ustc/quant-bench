# Build Dockerfile.v1 first for a clean install. Keep v1 available for replay.
FROM quant-bench-research:1
USER root
COPY requirements-v2.txt /tmp/requirements-v2.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements-v2.txt && pip check
# Reuse the OpenMP runtime shipped with the pinned scikit-learn wheel.
RUN ln -s $(find /usr/local/lib -name 'libgomp*.so*' -print -quit) /usr/lib/libgomp.so.1 && python -c 'import scipy, cvxpy, xgboost, lightgbm; assert {"CLARABEL","OSQP","SCS"} <= set(cvxpy.installed_solvers())'
USER 65534:65534

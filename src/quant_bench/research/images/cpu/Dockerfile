ARG PYTHON_BASE=python:3.12.10-slim-bookworm
FROM ${PYTHON_BASE}
USER root
RUN pip install --no-cache-dir numpy==2.2.6 pandas==2.2.3 scipy==1.15.3 scikit-learn==1.6.1 && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu
ENV HOME=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt && pip check
# Reuse the OpenMP runtime shipped with the pinned scikit-learn wheel.
RUN test -e /usr/lib/libgomp.so.1 || ln -s "$(find /usr/local/lib -name 'libgomp*.so*' -print -quit)" /usr/lib/libgomp.so.1
RUN python -c 'import scipy, cvxpy, xgboost, lightgbm; assert {"CLARABEL","OSQP","SCS"} <= set(cvxpy.installed_solvers())'
USER 65534:65534

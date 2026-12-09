ARG GPU_BASE
FROM ${GPU_BASE}

USER root

# Provide standard 'python' symlink expected by QuantBench container drivers
RUN ln -sf /usr/bin/python3 /usr/bin/python

# Install pinned quant / tabular ML / convex optimization stack without touching CUDA torch or numpy
COPY requirements.txt /tmp/requirements.txt
RUN python -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("numpy==" + version("numpy"))' > /tmp/constraints.txt && \
    pip install --no-cache-dir --break-system-packages --prefer-binary \
      -c /tmp/constraints.txt -r /tmp/requirements.txt && \
    rm -f /tmp/requirements.txt /tmp/constraints.txt

# Ensure /tmp and /work exist with proper permissions for both rlaunch/rjob and QuantBench read-only sandboxes
RUN mkdir -p /tmp /work && chmod 1777 /tmp && chmod 777 /work

# Clear inherited vLLM entrypoint so standard commands and cluster launchers work directly
ENTRYPOINT []
CMD ["bash"]

ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /work

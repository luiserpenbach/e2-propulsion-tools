# E2 Test Explorer as a container (Fly.io, or any Docker host).
# Build from the repository root, because h2cea reads ../baseline:
#     docker build -f h2cea/Dockerfile -t e2-test-explorer .
#     docker run -p 8600:8600 -e APP_PASSWORD=secret -v e2tests:/data e2-test-explorer
# RocketCEA has no Linux wheels: it is compiled from source, which needs gfortran.
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev gfortran gcc g++ make \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv
COPY h2cea/requirements-explorer.txt /tmp/
RUN /venv/bin/pip install --no-cache-dir -r /tmp/requirements-explorer.txt

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 libgfortran5 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /venv /venv
# RocketCEA writes its case files into its own package folder (cea_si.py)
RUN chmod -R a+rwX /venv/lib/python3.12/site-packages/rocketcea
WORKDIR /app
COPY baseline/ baseline/
COPY h2cea/h2cea/ h2cea/h2cea/
COPY h2cea/test_explorer.py h2cea/
WORKDIR /app/h2cea
ENV PATH=/venv/bin:$PATH HOST=0.0.0.0 PORT=8600 H2CEA_TEST_DIR=/data/hotfire_tests PYTHONUNBUFFERED=1
EXPOSE 8600
CMD ["python", "test_explorer.py", "--no-browser"]

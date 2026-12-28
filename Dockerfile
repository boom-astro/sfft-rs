# The images for jobs on OSG, published to GHCR and synced from there to CVMFS.
# Both hold forced-phot, under the name roman-phot too, sfft-alerts and the Python
# package sfft_rs, and `gpu` adds the library that sfft_rs needs to use a GPU: docker build --target cpu|gpu .
FROM rust:1.91-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/
RUN apt-get update && apt-get install -y --no-install-recommends g++ make perl && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p forced-phot -p sfft-alerts
RUN uv build --wheel --out-dir /wheels python

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS cuda
COPY cuda /cuda
RUN make -C /cuda

FROM python:3.12-slim-bookworm AS cpu
# The job script of skyportal/osg-skyportal-plugin finds the images with these.
RUN pip install --no-cache-dir astropy requests
COPY --from=build /src/target/release/forced-phot /src/target/release/roman-phot \
    /src/target/release/sfft-alerts /usr/local/bin/
RUN --mount=from=build,source=/wheels,target=/wheels pip install --no-cache-dir /wheels/*.whl
RUN forced-phot 0 0 < /dev/null && roman-phot 0 0 < /dev/null \
    && sfft-alerts model \
    && python -c "import requests, sfft_rs; from astropy.io.votable import parse_single_table"
CMD ["forced-phot"]

FROM cpu AS gpu
COPY --from=cuda /cuda/libsfft_cuda.so /usr/local/lib/
# The machines that build this have no GPU, so only see that the library loads.
RUN ldconfig && python -c "import ctypes; ctypes.CDLL('libsfft_cuda.so').sfft_device_count()"
CMD ["python"]

# roman-phot for jobs on OSG, published to GHCR and synced from there to CVMFS.
FROM rust:1.91-slim-bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p roman-phot

FROM python:3.12-slim-bookworm
# The job script of skyportal/osg-skyportal-plugin finds the images with these.
RUN pip install --no-cache-dir astropy requests
COPY --from=build /src/target/release/roman-phot /usr/local/bin/
RUN roman-phot 0 0 < /dev/null \
    && python -c "import requests; from astropy.io.votable import parse_single_table"
CMD ["roman-phot"]

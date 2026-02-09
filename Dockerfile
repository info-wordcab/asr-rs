FROM rust:1.83-bookworm AS build

RUN rustup toolchain install nightly-2025-11-01 \
    && rustup default nightly-2025-11-01 \
    && rustup target add x86_64-unknown-linux-musl

RUN apt-get update && apt-get install -y musl-tools && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY candle/ candle/
COPY asr-server/ asr-server/

RUN cd asr-server && \
    cargo build --release --bin asr-server \
    --target x86_64-unknown-linux-musl

FROM scratch
COPY --from=build /build/asr-server/target/x86_64-unknown-linux-musl/release/asr-server /server
ENV MODEL_DIR=/model
EXPOSE 8080
ENTRYPOINT ["/server"]

# Trappy engine server for Fly.io: the same Engine as deploy/modal/trappy.py,
# served by deploy/local/server.py. Built from the context that stage.sh makes.
FROM debian:bookworm-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates build-essential pkg-config libssl-dev && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.97.1 --profile minimal
COPY trappy/src /opt/trappy/src
COPY trappy/scripts /opt/trappy/scripts
RUN cd /opt/trappy/src && make -j"$(nproc)" profile-build ARCH=x86-64-avx2 COMP=gcc && ./stockfish bench 2>&1 | tail -3
COPY engine /engine
RUN cd /engine && /root/.cargo/bin/cargo build --release --locked

FROM python:3.12-slim-bookworm
RUN pip install --no-cache-dir python-chess==1.999 fastapi==0.135.1 uvicorn==0.38.0
COPY --from=build /opt/trappy/src/stockfish /opt/trappy/stockfish
COPY --from=build /engine/target/release/chess-engine /opt/engine/chess-engine
COPY models /models
COPY app /app
ENV TRAPPY_BINARY=/opt/trappy/stockfish \
    TRAPPY_POLICY_SERVER=/opt/engine/chess-engine \
    STUDENT_WEIGHTS=/models/student.stu \
    TRAPPY_HUMAN_NET=/models/pairmap.bin \
    TRAPPY_POLICY_NET=/models/pairpolicy.bin \
    TRAPPY_THREADS=8 \
    TRAPPY_HASH_MB=1024 \
    HOST=0.0.0.0 \
    PORT=8080 \
    HOST_LABEL=fly
WORKDIR /app/deploy/local
CMD ["python", "server.py"]

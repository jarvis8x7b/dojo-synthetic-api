# Multi-stage build for Nuitka compilation
FROM python:3.11-slim-buster AS runtime

WORKDIR /app

RUN apt-get update && apt-get install -y curl docker.io && \
    # Install NodeJS
    curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && \
    apt-get install -y nodejs && \
    # Clean up
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install ESLint from package.json
COPY package*.json ./
RUN npm install

# Copy the compiled standalone directory from CI/CD (will be available as build artifact)
COPY main.dist/ ./main.dist/
RUN chmod +x ./main.dist/main.bin

# Copy only non-Python files from commons (static resources, configs, etc.)
# Python source files are not needed since the app is compiled with Nuitka
COPY commons/ ./commons/

RUN find ./commons -name "*.py" -type f -delete && \
    find ./commons -name "__pycache__" -type d -exec rm -rf {} + || true

EXPOSE 5003

CMD ["./main.dist/main.bin", "--env_name", "prod"]

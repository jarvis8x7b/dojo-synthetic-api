# Multi-stage build for Node.js dependencies
FROM node:20-alpine AS node-builder

WORKDIR /app
COPY package*.json ./
RUN npm ci --only=production --no-optional

# Multi-stage build for optimized runtime
FROM python:3.11-alpine AS runtime

WORKDIR /app

# Install required system packages
RUN apk add --no-cache curl docker-cli

# Copy Node.js and npm from node-builder stage
COPY --from=node-builder /usr/local/bin/node /usr/local/bin/node
COPY --from=node-builder /usr/local/lib/node_modules /usr/local/lib/node_modules
COPY --from=node-builder /app/node_modules ./node_modules
COPY --from=node-builder /app/package*.json ./

# Create symlinks for npm and npx
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm && \
    ln -s /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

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

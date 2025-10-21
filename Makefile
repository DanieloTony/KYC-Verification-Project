APP_NAME=kyc-verification-api
IMAGE=$(APP_NAME):latest
CONTAINER=kyc-api

.PHONY: build up down logs restart shell test clean

build:
	docker compose build

up:
	docker compose up -d

restart:
	docker compose restart

logs:
	docker compose logs -f --tail=200

shell:
	docker compose exec api bash

test:
	docker compose run --rm api pytest -q

clean:
	docker compose down -v
	docker system prune -f

.PHONY: install demo api api-local tui test clean

install:
	.venv/bin/pip install -r requirements.txt

demo:
	.venv/bin/python -m fraud_engine.demo --transactions 80000 --live-events 16000

api:
	.venv/bin/python -m fraud_engine.api --model artifacts/model.joblib --host 0.0.0.0 --port 9101

api-local:
	.venv/bin/python -m fraud_engine.api --model artifacts/model.joblib --host 127.0.0.1 --port 9101

tui:
	.venv/bin/python -m fraud_engine.tui

test:
	.venv/bin/python -m unittest discover -s tests -v

clean:
	rm -rf reports artifacts __pycache__ fraud_engine/__pycache__ tests/__pycache__

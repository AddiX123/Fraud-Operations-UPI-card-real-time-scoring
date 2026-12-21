.PHONY: install demo api test clean

install:
	.venv/bin/pip install -r requirements.txt

demo:
	.venv/bin/python -m fraud_engine.demo --transactions 80000 --live-events 16000

api:
	.venv/bin/python -m fraud_engine.api --model artifacts/model.joblib --port 9101

test:
	.venv/bin/python -m unittest discover -s tests -v

clean:
	rm -rf reports artifacts __pycache__ fraud_engine/__pycache__ tests/__pycache__

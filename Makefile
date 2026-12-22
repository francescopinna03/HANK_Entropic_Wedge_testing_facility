PY ?= python3
R = results
MODEL = src/model.py src/entropic.py

all: $(R)/results.json $(R)/results_micro.json $(R)/results_economics.json figures/F4_resolution.pdf $(R)/results_ge.json $(R)/results_hank.json

$(R)/J8.npy: $(MODEL) scripts/run_all.py
	$(PY) scripts/run_all.py

$(R)/results.json: $(R)/J8.npy
	@touch $@

$(R)/results_micro.json: $(R)/results.json scripts/run_micro.py
	$(PY) scripts/run_micro.py

$(R)/results_ge.json: $(MODEL) src/closure.py scripts/run_ge.py
	$(PY) scripts/run_ge.py

$(R)/results_hank.json: $(MODEL) src/closure.py scripts/run_ge.py
	$(PY) scripts/run_ge.py --closure hank

$(R)/results_ge_%.json: $(MODEL) src/closure.py scripts/run_ge.py
	HANK_CALIBRATION=$* $(PY) scripts/run_ge.py

$(R)/results_hank_%.json: $(MODEL) src/closure.py scripts/run_ge.py
	HANK_CALIBRATION=$* $(PY) scripts/run_ge.py --closure hank

$(R)/results_channels_hank.json: $(MODEL) src/closure.py src/channels.py scripts/run_channels.py
	$(PY) scripts/run_channels.py --closure hank

$(R)/results_channels_hank_expectations.json: $(MODEL) src/closure.py src/channels.py scripts/run_channels.py
	$(PY) scripts/run_channels.py --closure hank --expectations

$(R)/results_exact_reopt.json: src/model.py src/exact.py src/channels.py scripts/run_exact_reopt.py
	$(PY) scripts/run_exact_reopt.py

$(R)/results_economics.json: src/model.py src/exact.py src/plotstyle.py scripts/economics.py
	$(PY) scripts/economics.py

$(R)/results_incidence.json: src/model.py src/exact.py scripts/economics.py
	HANK_CALIBRATION=tariff $(PY) scripts/economics.py --incidence
	HANK_CALIBRATION=tariff_low $(PY) scripts/economics.py --incidence

$(R)/results_survey.json: src/model.py src/data.py scripts/economics.py data/survey_microdata.csv data/survey_labour.csv
	HANK_CALIBRATION=liquid $(PY) scripts/economics.py --survey

figures/F4_resolution.pdf: $(R)/results.json $(R)/results_micro.json src/plotstyle.py scripts/figures.py
	$(PY) scripts/figures.py

docs: all
	cd docs && latexmk -pdf -interaction=nonstopmode code_note.tex numerical_appendix.tex

data:
	$(PY) scripts/run_data.py

clean:
	rm -f $(R)/*.npy $(R)/results_hank*.json $(R)/results_ge_*.json
	rm -rf src/__pycache__

.PHONY: all docs data clean

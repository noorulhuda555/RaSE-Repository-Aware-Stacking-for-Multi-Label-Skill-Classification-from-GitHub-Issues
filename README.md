**create a virtual environemnt**

	python -m venv .venv

	.\.venv\Scripts\Activate.ps1

**install dependencies**

	pip install -r requirements.txt

**run commands**

**for leaky protocol (comparing to leaky baseline)**

	python main.py data\skillscope_data.db --protocol baseline --save-model --model-dir model_artifacts --output results_leaky.json 

**for original protocol fair comparsion (Non leaky baseline)**

	python main.py data\skillscope_data.db --save-model --model-dir model_artifacts --output results_nonleaky.json

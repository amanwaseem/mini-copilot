import pytest

# A tiny training corpus, so no test needs the downloaded dataset.
CORPUS = [
    "import os\nimport sys\n\ndef main():\n    print('hello')\n\nif __name__ == '__main__':\n    main()\n",
    "import os\nimport json\n\ndef load(path):\n    with open(path) as f:\n        return json.load(f)\n",
    "import os\n\ndef main():\n    print('world')\n",
]


@pytest.fixture
def corpus() -> list[str]:
    return list(CORPUS)

import pytest

from creditrisk.pipeline import run


@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory):
    """Exécute tout le pipeline sur 12 000 prêts synthétiques, dans un dossier temporaire."""
    root = tmp_path_factory.mktemp("project")
    metrics = run(root=root, synthetic=True, n_synthetic=12000, update_readme=False, verbose=False)
    return root, metrics

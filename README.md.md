<h1 align="center">AI Disaster Evacuation &amp; Shelter Allocation System</h1>
<p align="center"><strong>Intelligent Search · Resource Allocation · Machine Learning · Local RAG</strong></p>
<p align="center">An academic Python project that combines AI algorithms, a FastAPI backend and an interactive dashboard to simulate evacuation planning and shelter management.</p>
<p align="center">
<img src="https://img.shields.io/badge/Python-3.12-0ea5e9?style=for-the-badge&logo=python&logoColor=white&labelColor=0f172a" alt="Python 3.12">
<img src="https://img.shields.io/badge/FastAPI-REST%20API-22d3ee?style=for-the-badge&logo=fastapi&logoColor=white&labelColor=0f172a" alt="FastAPI">
<img src="https://img.shields.io/badge/Scikit--learn-ML-0ea5e9?style=for-the-badge&logo=scikitlearn&logoColor=white&labelColor=0f172a" alt="Scikit-learn">
<img src="https://img.shields.io/badge/AI-Search%20%26%20Optimization-22d3ee?style=for-the-badge&labelColor=0f172a" alt="AI algorithms">
<img src="https://img.shields.io/badge/Ollama-Local%20RAG-0ea5e9?style=for-the-badge&logo=ollama&logoColor=white&labelColor=0f172a" alt="Ollama">
</p>
<p align="center">
<a href="#project-overview"><img src="https://img.shields.io/badge/Overview-0f172a?style=for-the-badge" alt="Overview"></a>
<a href="#implemented-features"><img src="https://img.shields.io/badge/Features-0f172a?style=for-the-badge" alt="Features"></a>
<a href="#evaluation-results"><img src="https://img.shields.io/badge/Results-0ea5e9?style=for-the-badge" alt="Results"></a>
<a href="#getting-started"><img src="https://img.shields.io/badge/Quick%20Start-22d3ee?style=for-the-badge" alt="Quick Start"></a>
<a href="#api-reference"><img src="https://img.shields.io/badge/API%20Reference-0f172a?style=for-the-badge" alt="API Reference"></a>
</p>

---

## Project Overview

This project was developed to apply artificial intelligence concepts to a simulated disaster evacuation problem. It models groups of people, shelters with limited capacity and a small road network containing risk values and blocked roads. The application calculates evacuation routes, assigns groups to available shelters and updates the simulation when roads close or groups arrive.

Separate experiments explore classical search, optimization, risk classification, regression, clustering and neural networks. A local document question-answering component uses retrieval and an Ollama language model, while a rule-based assistant answers supported questions directly from the application state.

> [!IMPORTANT]
> This is an educational simulation, not an operational emergency management system. Maps, populations, risks and training data are synthetic. Results do not demonstrate real-world evacuation or flood-forecasting reliability.

| Project snapshot | Details |
|---|---|
| Purpose | Evacuation planning and shelter allocation simulation |
| Interface | Browser dashboard and REST API |
| API version | `0.4.0` (as defined in `api.py`) |
| Language | Python 3.12.10 in the supplied project environment |
| Default scenario | 3 groups, 45 people, 2 shelters, 40 total seats |
| State storage | In-memory simulation state |
| AI components | Classical search, optimization, ML, ANN, RNN and optional local RAG |

## Implemented Features

| Component | Implemented functionality |
|---|---|
| Evacuation routing | Risk-weighted A* routing; blocked roads excluded |
| Shelter allocation | Priority-based assignment of whole groups, capacity checks and reasons for unallocated groups |
| Interactive simulation | Change road status, confirm arrivals, recalculate plans and view updated counts |
| Dashboard | Visualize the fictional map, allocations, shelter occupancy and simulation state |
| Search experiments | BFS, DFS, UCS, greedy best-first search, A* and beam search |
| Optimization | Branch and bound, hill climbing and genetic allocation experiments |
| Adversarial planning | Minimax and alpha-beta pruning under simulated road disruptions |
| Knowledge-based AI | Rule-based priority inference and fuzzy risk scoring |
| Machine learning | Risk classification, clustering and water-depth regression using synthetic data |
| Neural networks | Custom NumPy ANN, scikit-learn MLP comparison and custom RNN for one-step depth prediction |
| Evaluation | Saved validation metrics, held-out test results, model artifacts and controlled algorithm benchmarks |
| Question answering | Rule-based live-state answers and optional document-grounded retrieval with Ollama |
| REST API | Pydantic request validation, state version checks and documented endpoints |

The dashboard uses the routing and priority allocation logic in the simulation backend. The additional search, optimization and machine-learning modules are standalone experiments; they are not automatically used to make live dashboard predictions or decisions.

## Application Architecture

```mermaid
flowchart TD
    A[Browser dashboard] <--> B[FastAPI endpoints]
    B --> C[Versioned simulation state]
    C --> D[Priority shelter allocation]
    D --> E[Risk-weighted A star routing]
    C --> F[Live state snapshot]
    B --> G{Question mode}
    G -->|Live| F
    G -->|Documents| H[Local retrieval and Ollama]
    H --> I[Source-grounded answer or abstention]
    J[Synthetic datasets] --> K[Standalone ML and neural network experiments]
    L[Search and optimization experiments] --> M[Saved benchmarks]
    K --> N[Saved models and evaluation metrics]
    classDef navy fill:#0f172a,stroke:#0ea5e9,color:#ffffff,stroke-width:2px;
    classDef blue fill:#082f49,stroke:#22d3ee,color:#ffffff,stroke-width:2px;
    class B,C,G navy;
    class A,D,E,F,H,I,J,K,L,M,N blue;
```

### Routing and allocation

A* uses the fictional map's straight-line distance as its heuristic and the following cost for open roads:

`Road cost = distance + 2 × risk`

Risk values range from 0 to 1. The allocator processes critical, high and normal priority groups in descending priority order, then chooses the lowest-cost reachable shelter with sufficient capacity for the entire group. The project distinguishes planned allocations from confirmed arrivals, and does not treat a planned reservation as physical occupancy.

### Simulation consistency

- State updates use an `expected_version` field to reject stale requests.
- The backend uses a reentrant lock for shared state and a separate lock for document requests.
- The snapshot checks population totals and shelter capacity consistency.
- Road status and arrival changes are reflected in the next calculated plan.

## Technology Stack

<p align="center">
<img src="https://img.shields.io/badge/NumPy-0f172a?style=for-the-badge&logo=numpy&logoColor=22d3ee" alt="NumPy">
<img src="https://img.shields.io/badge/Pandas-0f172a?style=for-the-badge&logo=pandas&logoColor=22d3ee" alt="Pandas">
<img src="https://img.shields.io/badge/Pydantic-0f172a?style=for-the-badge&logo=pydantic&logoColor=22d3ee" alt="Pydantic">
<img src="https://img.shields.io/badge/HTML-0f172a?style=for-the-badge&logo=html5&logoColor=22d3ee" alt="HTML">
<img src="https://img.shields.io/badge/JavaScript-0f172a?style=for-the-badge&logo=javascript&logoColor=22d3ee" alt="JavaScript">
<img src="https://img.shields.io/badge/Git-0f172a?style=for-the-badge&logo=git&logoColor=22d3ee" alt="Git">
</p>

| Technology | Role |
|---|---|
| FastAPI, Uvicorn, Pydantic | HTTP API, ASGI server and validated request bodies |
| NumPy | Numerical arrays, custom neural networks and vector retrieval |
| Pandas | Synthetic datasets and experiment reporting |
| Scikit-learn | Classification, regression, clustering, preprocessing and metrics |
| Joblib | Saved scikit-learn artifacts |
| Matplotlib | Validation analysis plots |
| HTML, CSS, JavaScript | Browser dashboard served by FastAPI |
| PyPDF | PDF text extraction for optional document indexing |
| Ollama | Local embeddings and source-passage selection via HTTP |
| Python standard library | Search queues, simulation, JSON, CSV, hashing, locks and HTTP requests |

## Project Structure

The project uses a flat Python module layout. The following is a grouped view of the repository and its supporting files.

```text
AI-Disaster-Evacuation-System/
├── api.py                      # FastAPI application
├── dashboard.html              # Browser dashboard
├── main.py                     # Python/environment diagnostic
├── data.py                     # Groups and shelters
├── map_data.py                 # Fictional road network
├── state_manager.py            # State and versioned updates
├── live_state.py               # Validated state snapshots
├── allocation.py               # Priority allocation
├── astar_routing.py            # Risk-weighted A* routes
├── qa_service.py               # Question mode selection
├── ...                         # Search, optimization, ML and RAG modules
├── documents/
│   └── sources.json             # External source metadata
├── ml_data/                    # Synthetic tabular splits and metadata
├── sequence_data/              # Synthetic sequence splits and metadata
├── models/                     # Trained artifacts, metrics and benchmarks
├── requirements.txt            # Pinned environment dependencies
├── .gitignore                  # Private and generated file exclusions
└── README.md
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `api.py`, `dashboard.html` | API routes, request schemas, locks and browser interface |
| `main.py` | Prints Python version and whether a virtual environment is active |
| `data.py`, `map_data.py` | Initial group/shelter records and road definitions |
| `state_manager.py`, `live_state.py` | Planning, road updates, arrivals, capacity and population reporting |
| `validation.py`, `allocation_checks.py` | Input validation and allocation consistency checks |
| `allocation.py`, `astar_routing.py` | Main simulation allocation and routing |
| `routing.py`, `ucs_routing.py`, `greedy_routing.py`, `search_experiments.py` | BFS, UCS, greedy, DFS and beam search experiments |
| `branch_bound.py`, `hill_climbing.py`, `genetic_allocation.py` | Alternative allocation optimization algorithms |
| `scenario_engine.py`, `minimax_planner.py`, `alpha_beta_planner.py` | Simulate planning moves and disruptions; compare adversarial search strategies |
| `expert_system.py`, `fuzzy_risk.py` | Rule-based priority and fuzzy risk calculations |
| `generate_ml_data.py`, `generate_sequence_data.py` | Reproducible synthetic datasets |
| `train_classifiers.py`, `cluster_scenarios.py`, `train_regression.py` | Classification, clustering and regression training |
| `simple_ann.py`, `train_ann.py`, `compare_ann.py` | Custom ANN, training and library ANN comparison |
| `simple_rnn.py`, `train_rnn.py` | Custom recurrent network and one-step sequence training |
| `plot_validation.py` | Validation analysis and visualization |
| `final_benchmarks.py`, `final_classification_test.py`, `final_numeric_test.py` | Controlled benchmarks and held-out evaluation |
| `qa_service.py`, `rag_answer.py` | Rule-based live answers and document-grounded answers |
| `download_guide.py`, `ingest_documents.py`, `build_vector_index.py`, `retrieve_documents.py` | Download reference, extract chunks, embed/index and retrieve passages |
| `check_local_llm.py`, `rag_checks.py`, `qa_guard_checks.py` | Local model connectivity and question-answering checks |

The local `.venv/`, caches, downloaded reference PDF, `rag_data/` and duplicate `final_evaluation_results.zip` are excluded under the proposed `.gitignore`. The source manifest stays available to document provenance. Document mode needs local indexing before use.

## Evaluation Results

Results below are from the saved project artifacts, not a new training run. The datasets are synthetic and split by scenario or whole sequence event to reduce leakage between partitions.

### Risk classification — held-out test

| Model | Accuracy | Macro F1 | High-risk recall |
|---|---:|---:|---:|
| Custom ANN | **87.33%** | **0.881** | **97.50%** |
| Logistic regression | 86.67% | 0.873 | 95.00% |
| Library ANN | 83.33% | 0.843 | 85.00% |
| KNN | 79.33% | 0.801 | 90.00% |
| Naive Bayes | 74.67% | 0.758 | 90.00% |
| Decision tree | 68.67% | 0.703 | 82.50% |

Source: [`models/final_classification/test_metrics.csv`](models/final_classification/test_metrics.csv). The custom ANN was selected using validation Macro F1, followed by high-risk recall and accuracy as tie-breakers.

### Water-depth regression — held-out test

| Model | MAE (m) | RMSE (m) | R² |
|---|---:|---:|---:|
| Mean baseline | 0.8423 | 0.9551 | -0.0154 |
| Linear regression | **0.2545** | **0.3218** | **0.8847** |
| Decision tree | 0.2676 | 0.3377 | 0.8730 |

Source: [`models/final_numeric/regression_test_metrics.csv`](models/final_numeric/regression_test_metrics.csv).

### One-step sequence prediction — held-out test

| Model | MAE (m) | RMSE (m) | R² |
|---|---:|---:|---:|
| Persistence baseline | 0.03639 | 0.04633 | 0.9880 |
| Custom RNN | **0.03171** | **0.03971** | **0.9912** |

Source: [`models/final_numeric/sequence_test_metrics.csv`](models/final_numeric/sequence_test_metrics.csv). The model predicts the next simulation step using observed past values; it is not a recursive or real-time flood forecast.

### Clustering and algorithm benchmarks

| Clustering method | Training scenarios | Clusters | Silhouette score |
|---|---:|---:|---:|
| K-means | 140 | 3 | 0.2919 |
| Hierarchical | 140 | 3 | 0.2069 |

Source: [`models/clustering/comparison.csv`](models/clustering/comparison.csv).

The controlled search and allocation benchmarks cover four route maps, three allocation scenarios and two even planner depths. Saved results include route costs, allocation scores and execution timings. See [`models/final_benchmarks/`](models/final_benchmarks/). These small experiments do not establish general scalability or operational effectiveness.

<p align="center"><img src="models/validation_analysis.png" width="85%" alt="Saved model validation analysis"></p>

## Getting Started

### Prerequisites

- Windows PowerShell, Git and Python 3.12 (the supplied environment uses 3.12.10).
- Internet access for dependency installation and optional reference/model downloads.
- Ollama only if you want to use document question answering. The dashboard and live-state assistant do not require it.

### 1. Clone and enter the repository

```powershell
git clone https://github.com/huzaifa2612/AI-Disaster-Evacuation-System.git
cd AI-Disaster-Evacuation-System
```

### 2. Create and activate a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use a process-scoped policy for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

The requirements file is an environment snapshot supplied by the project developer. Keep compatible library versions when loading the saved models. Only load serialized model files from a trusted source.

### 4. Run the application

From the repository root:

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

For local development, append `--reload`. The `main.py` file is a diagnostic script, not the web server entry point.

<p align="center"><strong>Open after the local server starts:</strong></p>
<p align="center">
<a href="http://127.0.0.1:8000/dashboard"><img src="https://img.shields.io/badge/Dashboard-0ea5e9?style=for-the-badge" alt="Dashboard"></a>
<a href="http://127.0.0.1:8000/docs"><img src="https://img.shields.io/badge/Swagger%20UI-22d3ee?style=for-the-badge&logo=swagger&logoColor=0f172a" alt="Swagger UI"></a>
<a href="http://127.0.0.1:8000/redoc"><img src="https://img.shields.io/badge/ReDoc-0f172a?style=for-the-badge" alt="ReDoc"></a>
</p>

| Local page | URL |
|---|---|
| Dashboard | `http://127.0.0.1:8000/dashboard` |
| Swagger UI | `http://127.0.0.1:8000/docs` |
| ReDoc | `http://127.0.0.1:8000/redoc` |

## API Reference

All paths are relative to `http://127.0.0.1:8000`. Successful responses return HTTP 200. The dashboard route is excluded from the OpenAPI schema.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | API status and simulation flag |
| GET | `/api/state` | Current population, shelters, allocations and blocked roads |
| GET | `/api/map` | Fictional map positions, roads and allocations |
| POST | `/api/roads` | Block or reopen a road using the current state version |
| POST | `/api/arrivals` | Confirm an allocated group's arrival |
| POST | `/api/ask` | Ask a live-state or document question |
| GET | `/dashboard` | Serve the HTML dashboard |

### Example: inspect the initial simulation

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/state
```

Selected fields from the initial snapshot (the full response also contains shelters, allocations and blocked roads):

```json
{
  "source": "application_state",
  "simulation": true,
  "version": 0,
  "population": {
    "total": 45,
    "confirmed": 0,
    "waiting": 45,
    "planned_waiting": 35,
    "unallocated_waiting": 10
  }
}
```

### Example: update a road and confirm an arrival

```powershell
$base = "http://127.0.0.1:8000"
$state = Invoke-RestMethod "$base/api/state"
$road = @{ start = "B"; end = "S2"; blocked = $false; expected_version = $state.version } | ConvertTo-Json
$state = Invoke-RestMethod "$base/api/roads" -Method Post -ContentType "application/json" -Body $road
$state.allocations
```

After checking that `G1` is allocated and has not already arrived:

```powershell
$arrival = @{ group_id = "G1"; expected_version = $state.version } | ConvertTo-Json
Invoke-RestMethod "$base/api/arrivals" -Method Post -ContentType "application/json" -Body $arrival
```

Both mutation endpoints return an updated state snapshot. Refresh state before each subsequent update.

### Example: ask a live-state question

```powershell
$body = @{ question = "population"; mode = "live" } | ConvertTo-Json
Invoke-RestMethod "http://127.0.0.1:8000/api/ask" -Method Post -ContentType "application/json" -Body $body
```

Example response from a fresh simulation:

```json
{
  "status": "answered",
  "answer": "Total=45; confirmed=0; waiting=45; planned_waiting=35; unallocated_waiting=10.",
  "mode": "live",
  "sources": [{"type": "application_state", "version": 0}],
  "simulation": true
}
```

### Validation and error handling

| HTTP status | Meaning in this API |
|---|---|
| 200 | Successful request; unsupported live queries may return `status: not_found` in the body |
| 400 | Invalid road or arrival operation, or whitespace-only question |
| 409 | Stale simulation version; refresh the current state before retrying |
| 422 | Invalid request schema, missing fields, invalid types or unsupported question mode |
| 503 | Document assistant is busy or its required service/data is unavailable |

Pydantic models forbid extra fields and use strict validation. Road and group IDs are constrained to 1–20 characters, the question to 1–500 characters, and `expected_version` must be nonnegative. The question mode is `live` or `documents`.

## Optional Local Document Assistant

The live assistant answers supported questions such as `capacity S1`, `population`, `route G2` and `blocked roads` directly from state; it is not an LLM-based live-data predictor.

Document mode is a separate retrieval-augmented workflow. It retrieves relevant PDF passages using normalized embeddings and asks a local model to select a candidate passage. The answer is copied from the selected source, with a page/source reference, or the system abstains when evidence is insufficient. Current simulation questions are redirected to live mode when recognized as such.

### Configure Ollama and build local data

Install Ollama separately and ensure its local service is running at `http://127.0.0.1:11434`. In a terminal:

```powershell
ollama pull all-minilm:22m
ollama pull llama3.2:3b
```

With the Python environment active, run these from the repository root:

```powershell
python check_local_llm.py
python download_guide.py
python ingest_documents.py
python build_vector_index.py
```

The downloader references the American Red Cross Flood Preparedness Checklist. Use the document according to its applicable terms and keep the downloaded PDF and derived index local unless redistribution permission is established. This guide is US-oriented educational reference material, not Pakistan-specific official instructions.

After starting the API, select document mode on the dashboard or call:

```powershell
$body = @{ question = "Where should I go before flooding begins?"; mode = "documents" } | ConvertTo-Json
Invoke-RestMethod "http://127.0.0.1:8000/api/ask" -Method Post -ContentType "application/json" -Body $body
```

No cloud API key or `.env` file is required by the supplied implementation. The Ollama URL and model names are defined in the local RAG modules. The backend permits only one document request at a time.

## Checks and Reproducing Experiments

Run the lightweight checks with the environment active:

```powershell
python allocation_checks.py
python live_state.py
python qa_service.py
```

The project also includes standalone training and evaluation scripts. For the supplied saved results, keep the datasets and model artifacts unchanged; final evaluation scripts check hashes and frozen selection information. To reproduce the experiments in a separate working copy:

```powershell
python generate_ml_data.py
python train_classifiers.py
python train_ann.py
python compare_ann.py
python cluster_scenarios.py
python train_regression.py
python generate_sequence_data.py
python train_rnn.py
python plot_validation.py
python final_benchmarks.py
python final_classification_test.py
python final_numeric_test.py
```

Regeneration can change saved artifacts; review the frozen evaluation manifests before rerunning final tests. Optional RAG checks (`rag_checks.py` and `qa_guard_checks.py`) require the local resources and/or mocks used by those scripts. These are script-based checks, not a claimed Pytest test suite.

## Current Limitations

- Simulation uses a small fictional map, fixed initial groups and limited shelter capacity; no real geospatial or live disaster feed is connected.
- State is stored in process memory and resets when the application restarts. No database or authentication is implemented.
- ML and neural-network results use synthetic datasets and are not integrated into live routing decisions.
- Document answers depend on local model availability and indexed reference material. The guard logic is not a guarantee against all incorrect or unsafe answers.
- No public deployment, production readiness or real-world emergency validation is claimed.

## Learning Outcomes

This academic project provided practical experience with graph search, heuristic design, constrained resource allocation, adversarial planning, supervised and unsupervised learning, neural networks, evaluation methodology, API development and local retrieval-augmented question answering. It also demonstrates how to separate a working simulation interface from experimental model training and evaluation.

## Author and Repository

Academic group project — AI Disaster Evacuation & Shelter Allocation System.

<p align="center">
<a href="https://github.com/huzaifa2612"><img src="https://img.shields.io/badge/GitHub-Profile-0f172a?style=for-the-badge&logo=github&logoColor=white" alt="GitHub profile"></a>
<a href="https://github.com/huzaifa2612/AI-Disaster-Evacuation-System"><img src="https://img.shields.io/badge/View-Repository-0ea5e9?style=for-the-badge&logo=github&logoColor=white" alt="Repository"></a>
</p>

---

<p align="center"><strong>AI Disaster Evacuation &amp; Shelter Allocation System</strong></p>
<p align="center">Academic AI project · Simulation, experimentation and practical software engineering</p>
<p align="center">
<img src="https://img.shields.io/badge/SEARCH-0f172a?style=flat-square" alt="Search">
<img src="https://img.shields.io/badge/OPTIMIZATION-0f172a?style=flat-square" alt="Optimization">
<img src="https://img.shields.io/badge/MACHINE%20LEARNING-0f172a?style=flat-square" alt="Machine learning">
<img src="https://img.shields.io/badge/FASTAPI-0f172a?style=flat-square" alt="FastAPI">
</p>

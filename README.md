# Systematic Mapping of Attention Head Functionality in Transformer Models

This repository implements the methodology described in "Systematic Mapping of Attention Head Functionality in Transformer Models" - a comprehensive framework for automatically discovering and scoring functional roles of attention heads using **two complementary scoring dimensions**.

## Methodology Overview

Our approach evaluates attention heads along **two scoring dimensions**:

1. **Mappings Dimension**: Measures attention heads based on their token-to-token mapping behavior (extending the MAPS framework)
2. **Salient Inputs Domain Dimension**: Measures attention heads based on their sensitivity to specific input domains

Both dimensions use self-supervised workflows without relying on external datasets. This dual evaluation provides complementary perspectives for understanding attention head functionality.

## Core Methodological Components

The workflow consists of four main components, each mapped to specific code modules:

### (i) Clustering Attention Heads using Similarity Scores

**Implementation**: `new_code/new_src/attention_head_analysis_pipeline.py` (Matrix Generation) + `new_code/new_src/head_clustering_analysis_v2.py` (Clustering)

We compute similarity scores between attention heads using two separate metrics:

- **Mapping Similarity (Matrix B)**: Uses MAPS scoring method where top mappings from one head serve as a dataset to evaluate another head
  - Formula: `MappingSim(h_src, h_tgt) = (1/(n·k_src)) * Σ_i Σ_j a(i,j;h_s,h_t)`
  - Implemented in: `AttentionHeadAnalyzer.build_head_similarity_matrices()` with `output_metrics="mapping"`

- **Salient Input Similarity (Matrix A)**: Measures overlap between top salient token sets
  - Formula: `SaliencyOverlap(h_i, h_j) = |S_i ∩ S_j| / n`
  - Implemented in: `AttentionHeadAnalyzer.build_head_similarity_matrices()` with `output_metrics="intersection"`

**Clustering Methods**: Both non-overlapping and overlapping clustering based on similarity thresholds
- **Non-overlapping**: Connected components via DFS in similarity graph
- **Overlapping**: Score-based node processing with sub-cluster removal and merging

### (ii) Synthetic Dataset Generation

**Implementation**: `new_code/new_src/attention_head_analysis_pipeline.py` + `new_code/new_src/gemini_prompting.py`

For each head cluster, we generate synthetic datasets representing the discovered functionality:

- **Mappings Inferring**: Select top-p most common (source, target) pairs across cluster heads
- **Salient Inputs Inferring**: Select top-p most common input tokens across cluster heads

**Process**:
1. `AttentionHeadAnalyzer.generate_dataset()` - Main orchestration
2. `create_analysis_and_mapping_prompt()` - Generate LLM prompts for functionality inference
3. `GeminiSession.send_message()` - Use LLM to infer functionality and generate datasets
4. Results saved to: `output/<model>/descriptions/` and `output/<model>/dataset/`

### (iii) Cluster-Level Validation of Discovered Functionalities

**Implementation**:
- **Matrix A (Salient Inputs)**: `new_code/new_src/cluster_validation_pipeline_matrix_a_with_validation.py`
- **Matrix B (Mappings)**: `new_code/new_src/cluster_validation_pipeline_matrix_b_optimized.py`

We validate that inferred functionalities discriminate cluster members from non-members:

**Salient Inputs Coverage**:
```
Coverage_SI(h, D_c) = |S_h ∩ D_c| / |D_c|
```
Where S_h is top-n salient tokens from head h, D_c is cluster c's probe set.

**Mappings Coverage**:
```
Coverage_Map(h, P_c) = |M_h ∩ P_c| / |P_c|
```
Where M_h is head h's mapping set, P_c is cluster c's mapping probe set.

**Validation Metrics**:
- Coverage Lift: `μ_in(c) / μ_out(c)` - measures discrimination quality
- Statistical significance testing for cluster quality

### (iv) Scoring and Expanding Coverage of Attention Heads

**Implementation**: `analysis/head_level_analysis.py`

For each validated functionality, we evaluate every attention head and assign binary labels:

**Binary Assignment**:
- `A_SI(h,c) = 1` if `Coverage_SI(h,c) ≥ τ_SI(c)`, else 0
- `A_Map(h,c) = 1` if `Coverage_Map(h,c) ≥ τ_Map(c)`, else 0

**Name-level Deduplication**: Merge labels sharing the same canonical dataset name per head.

## Project Structure

```
├── MAPS_legacy/                    # Original MAPS implementation
│   └── src/
│       ├── maps.py                 # Core MAPS functionality
│       ├── utils.py                # Utility functions for attention analysis
│       └── experiment*.py          # Legacy experiment scripts
│
├── new_code/new_src/              # Main pipeline implementation
│   ├── attention_head_analysis_pipeline.py    # Core pipeline + Matrix generation
│   ├── head_clustering_analysis_v2.py         # Clustering algorithms
│   ├── cluster_validation_pipeline_matrix_a_with_validation.py  # Matrix A validation
│   ├── cluster_validation_pipeline_matrix_b_optimized.py       # Matrix B validation
│   ├── gemini_prompting.py        # LLM integration for dataset generation
│   ├── pipeline_utils.py          # Shared utilities and caching
│   └── salient_pipeline.py        # Salient token extraction
│
├── analysis/                      # Final analysis and scoring
│   ├── head_level_analysis.py     # Head-level assignment (Component iv)
│   ├── clustering_outcomes_analysis.py  # Cluster quality analysis
│   └── create_simplified_layer_csv.py   # Results summarization
│
├── attention_demo/                # Interactive demonstrations
├── config.yaml                   # Model and API configuration
└── requirements.txt              # Python dependencies
```


## Legacy MAPS Implementation

The `MAPS_legacy/` directory contains the original MAPS implementation referenced in the paper. The new pipeline extends this framework with the dual-dimensional evaluation approach described above.
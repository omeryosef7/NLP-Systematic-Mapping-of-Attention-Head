# Attention Head Analysis Demo

An interactive Python demo for exploring attention head patterns across transformer models with rich dataset concepts and linguistic functions.

## 🎯 Features

- **Multi-Model Support**: Analyze GPT-2, GPT-2-XL, and Gemma-2 models
- **Method Comparison**: Compare Salient Concepts Analysis vs Word Mapping Functions approaches  
- **Interactive Visualization**: Click-to-explore attention head heatmaps
- **Rich Dataset Information**: View AI-generated concepts like "Dynamic Systems", "Word Completion"
- **Sample Data Display**: See actual tokens (Salient Concepts) or word pairs (Word Mappings) 
- **Confidence Scoring**: AI confidence levels for concept identification
- **Flexible Filtering**: Adjustable score thresholds and comprehensive data selection

## 🚀 Quick Start

1. **Install Dependencies**:
   ```bash
   cd attention_demo
   pip install -r requirements.txt
   ```

2. **Run the Demo**:
   ```bash
   streamlit run main.py
   ```

3. **Explore the Interface**:
   - Select model, method, and k-value from the sidebar
   - Adjust the score threshold (default: 0.15)
   - Click on attention heads in the heatmap to see dataset details
   - Explore expandable cards showing concepts, functions, and sample data

## 📊 Enhanced Display

### Salient Concepts Analysis
- **Concept**: "Dynamic Systems and Diversity"  
- **Sample Tokens**: `Flux`, `Evolve`, `Variety`, `System`
- **Confidence**: 95% (Very High Confidence)

### Word Mapping Functions  
- **Function**: "Word completion by concatenation"
- **Sample Pairs**: `run→running`, `jump→jumped`, `walk→walker`
- **Confidence**: 90% (High Confidence)

## 📁 Data Structure

The demo expects validation data in this structure:
```
../output/
├── gpt2/
│   ├── validation/
│   │   ├── matrix_a/k{50,100,200,500,1000}/
│   │   └── matrix_b/k{10,50}/
│   └── gemini_sessions/
│       ├── salient_concepts/threshold_*.csv
│       ├── salient_datasets/threshold_*.csv  
│       ├── mapping_functions/threshold_*.csv
│       └── mappings_datasets/threshold_*.csv
├── gpt2-xl/validation/...
└── gemma2/validation/...
```

## 🔧 Components

- **`main.py`**: Main Streamlit application with enhanced UI
- **`data_loader.py`**: Handles data loading including gemini session enrichment
- **`README.md`**: This documentation
- **`requirements.txt`**: Dependencies for the demo

## 🎮 Usage

1. **Model Selection**: Choose from GPT-2, GPT-2-XL, or Gemma-2
2. **Method Selection**: Salient Concepts Analysis or Word Mapping Functions  
3. **K Value**: Select the clustering parameter
4. **Score Threshold**: Filter heads by minimum attention score
5. **Head Analysis**: Click heads or use selector to view rich dataset information
6. **Concept Exploration**: Expand dataset cards to see detailed information

## ✨ New in This Version

- 🎨 **Rich Dataset Concepts**: Instead of cryptic cluster IDs, see meaningful descriptions
- 🔍 **Sample Data Visualization**: View actual tokens and word mappings  
- 📈 **Confidence Indicators**: AI-generated confidence scores with visual indicators
- 🎯 **Enhanced UI**: Expandable cards, better layouts, and clearer information hierarchy
- 🚀 **Better Performance**: Cached gemini session data for faster loading

Transform your attention analysis from technical cluster IDs to intuitive dataset concepts!
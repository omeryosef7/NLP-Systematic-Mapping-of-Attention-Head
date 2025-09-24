import pytest
from unittest.mock import patch, MagicMock, mock_open
import os
import sys
import json
import tempfile
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
# Import the module and classes to test
import new_code.new_src.attention_head_analysis_pipeline as ahap

# Test save_list_of_lists_to_csv
@patch("builtins.open", new_callable=mock_open)
def test_save_list_of_lists_to_csv(mock_file):
    data = [["a", "b"], ["c", "d"]]
    header = ["col1", "col2"]
    ahap.save_list_of_lists_to_csv(data, header, "dummy.csv")
    mock_file.assert_called_once_with("dummy.csv", "w", newline='', encoding='utf-8')

# Test save_dict_to_csv
@patch("builtins.open", new_callable=mock_open)
def test_save_dict_to_csv(mock_file):
    data = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    ahap.save_dict_to_csv(data, "dummy.csv")
    mock_file.assert_called_once_with("dummy.csv", "w", newline='', encoding='utf-8')

def test_head_analysis_config_defaults():
    config = ahap.HeadAnalysisConfig()
    assert config.model_name == "gpt2-xl"
    assert config.k_salient_tokens == 15

# Test GeminiSession (mock API)
@patch("google.generativeai.GenerativeModel")
@patch("google.generativeai.configure")
def test_gemini_session_send_message(mock_configure, mock_model):
    mock_chat = MagicMock()
    mock_chat.send_message.return_value.text = "response"
    mock_model.return_value.start_chat.return_value = mock_chat
    session = ahap.GeminiSession(api_key="fake", model_name="fake-model")
    resp = session.send_message("hello")
    assert resp == "response"
    assert session.get_history_length() == mock_chat.history.__len__()

# Test AttentionHeadAnalyzer init and _setup_environment
@patch.object(ahap.AttentionHeadAnalyzer, '_load_model')
@patch.object(ahap.AttentionHeadAnalyzer, '_setup_llm')
def test_attention_head_analyzer_init(mock_setup_llm, mock_load_model):
    config = ahap.HeadAnalysisConfig()
    analyzer = ahap.AttentionHeadAnalyzer(config)
    assert analyzer.config == config
    mock_load_model.assert_called_once()
    mock_setup_llm.assert_called_once()

# Test extract_head_mappings (mock MAPS)
@patch.object(ahap.AttentionHeadAnalyzer, '_load_model')
@patch.object(ahap.AttentionHeadAnalyzer, '_setup_llm')
def test_extract_head_mappings(mock_setup_llm, mock_load_model):
    config = ahap.HeadAnalysisConfig()
    analyzer = ahap.AttentionHeadAnalyzer(config)
    analyzer.maps = MagicMock()
    analyzer.maps.get_salient_operations.return_value = (["tok1", "tok2"], [["a", "b"], ["c", "d"]])
    tokens, mappings = analyzer.extract_head_mappings(0, 0)
    assert tokens == ["tok1", "tok2"]
    assert mappings == [["a", "b"], ["c", "d"]]

# Test generate_mapping_description (mock Gemini) with realistic output
def test_generate_mapping_description_realistic():
    config = ahap.HeadAnalysisConfig()
    analyzer = ahap.AttentionHeadAnalyzer(config)
    analyzer.gemini = MagicMock()
    # Realistic Gemini output (JSON string)
    gemini_output = '{"Reasoning": "The input strings are all past tense verbs or related to time.", "Input strings": "Past tense verbs and temporal expressions.", "Observed pattern": "Maps past tense verbs to temporal context words (e.g., had -> earlier, were -> yesterday)."}'
    analyzer.gemini.send_message.return_value = gemini_output
    tokens = ["had", "were", "was", "became", "began"]
    mappings = [["earlier"], ["yesterday"], ["originally"], ["last"], ["earlier"]]
    desc = analyzer.generate_mapping_description(tokens, mappings)
    assert desc["Observed pattern"].startswith("Maps past tense verbs")
    assert "past tense" in desc["Input strings"].lower()

# Test generate_mapping_dataset (mock Gemini) with realistic output
def test_generate_mapping_dataset_realistic():
    config = ahap.HeadAnalysisConfig()
    analyzer = ahap.AttentionHeadAnalyzer(config)
    analyzer.gemini = MagicMock()
    # Realistic Gemini output (JSON string with dataset)
    gemini_output = '''[["had", "earlier"], ["were", "yesterday"], ["was", "originally"], ["became", "last"], ["began", "earlier"]]'''
    analyzer.gemini.send_message.return_value = gemini_output
    description = {"Observed pattern": "Past tense to temporal context", "Input strings": "Past tense verbs"}
    dataset = analyzer.generate_mapping_dataset("Past_Tense_Temporal_Context", description)
    assert ["had", "earlier"] in dataset
    assert ["were", "yesterday"] in dataset
    assert len(dataset) >= 5

# Test score_head_function with realistic mappings and dataset
@patch.object(ahap.AttentionHeadAnalyzer, 'extract_head_mappings')
def test_score_head_function_realistic(mock_extract):
    config = ahap.HeadAnalysisConfig()
    analyzer = ahap.AttentionHeadAnalyzer(config)
    # Use realistic mappings
    mock_extract.return_value = (
        ["had", "were", "was", "became", "began"],
        [["earlier"], ["yesterday"], ["originally"], ["last"], ["earlier"]]
    )
    target_dataset = [["had", "earlier"], ["were", "yesterday"], ["was", "originally"], ["became", "last"], ["began", "earlier"]]
    score = analyzer.score_head_function(0, 0, target_dataset, save_csv=False)
    assert score == 1.0

# Test _generate_analysis_summary
def test_generate_analysis_summary():
    config = ahap.HeadAnalysisConfig()
    analyzer = ahap.AttentionHeadAnalyzer(config)
    head_analyses = {
        "h1": {"description": {"Observed pattern": "p1", "Input strings": "i1"}, "dataset_size": 5},
        "h2": {"description": {"Observed pattern": "p2", "Input strings": "i2"}, "dataset_size": 10},
    }
    summary = analyzer._generate_analysis_summary(head_analyses)
    assert "total_heads_analyzed" in summary
    assert "pattern_distribution" in summary

# Test find_best_heads_for_function (mock score_head_function)
@patch.object(ahap.AttentionHeadAnalyzer, 'score_head_function')
def test_find_best_heads_for_function(mock_score):
    config = ahap.HeadAnalysisConfig()
    analyzer = ahap.AttentionHeadAnalyzer(config)
    analyzer.model = MagicMock()
    analyzer.model.cfg.n_layers = 2
    analyzer.model.cfg.n_heads = 2
    mock_score.side_effect = [0.5, 0.0, 0.7, 0.2]
    target_dataset = [["a", "b"]]
    best = analyzer.find_best_heads_for_function(target_dataset, top_k=2)
    assert isinstance(best, list)
    assert len(best) <= 2 
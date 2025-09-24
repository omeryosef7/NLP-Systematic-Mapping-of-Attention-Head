import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from data_loader import AttentionDataLoader
from typing import Dict, List, Optional
from streamlit_plotly_events import plotly_events

st.set_page_config(
    page_title="Attention Head Analysis Demo",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    """Load and cache the attention data."""
    loader = AttentionDataLoader()
    available_data = loader.scan_available_data()
    return loader, available_data

def calculate_deduplicated_count(clusters, loader, model, method):
    """Calculate the number of unique datasets after deduplication by description."""
    if not clusters:
        return 0
    
    # Collect display info for all datasets
    descriptions = set()
    for cluster in clusters:
        cluster_id = cluster['cluster_id']
        clustering_method = cluster['clustering_method']
        display_info = loader.get_cluster_display_info(
            cluster_id, clustering_method, model, method
        )
        descriptions.add(display_info['description'].lower())
    
    return len(descriptions)

def calculate_global_deduplicated_count(score_matrix, loader, model, method):
    """Calculate the total number of unique datasets across all heads after global deduplication by description."""
    if not score_matrix:
        return 0
    
    # Collect display info for all datasets across all heads
    descriptions = set()
    for head_data in score_matrix.values():
        clusters = head_data.get('clusters', [])
        for cluster in clusters:
            cluster_id = cluster['cluster_id']
            clustering_method = cluster['clustering_method']
            display_info = loader.get_cluster_display_info(
                cluster_id, clustering_method, model, method
            )
            descriptions.add(display_info['description'].lower())
    
    return len(descriptions)

def get_all_available_datasets(score_matrix, loader, model, method):
    """Get all unique datasets across all heads with their head associations."""
    if not score_matrix:
        return {}
    
    # Dictionary to store dataset info: {description.lower(): {display_info, heads}}
    datasets = {}
    
    for head_key, head_data in score_matrix.items():
        clusters = head_data.get('clusters', [])
        for cluster in clusters:
            cluster_id = cluster['cluster_id']
            clustering_method = cluster['clustering_method']
            score = cluster['score']
            
            display_info = loader.get_cluster_display_info(
                cluster_id, clustering_method, model, method
            )
            
            description_key = display_info['description'].lower()
            
            if description_key not in datasets:
                datasets[description_key] = {
                    'display_info': display_info,
                    'heads': []
                }
            
            # Check if this head already exists for this dataset
            existing_head_idx = None
            for i, existing in enumerate(datasets[description_key]['heads']):
                if existing['head_key'] == head_key:
                    existing_head_idx = i
                    break
            
            head_info = {
                'head_key': head_key,
                'layer': head_data['layer'],
                'head': head_data['head'],
                'score': score,
                'cluster_id': cluster_id,
                'clustering_method': clustering_method
            }
            
            if existing_head_idx is not None:
                # Head exists, keep the one with higher score
                if score > datasets[description_key]['heads'][existing_head_idx]['score']:
                    datasets[description_key]['heads'][existing_head_idx] = head_info
            else:
                # New head for this dataset
                datasets[description_key]['heads'].append(head_info)
    
    # Sort heads by score for each dataset (highest first)
    for dataset in datasets.values():
        dataset['heads'] = sorted(dataset['heads'], key=lambda x: x['score'], reverse=True)
    
    return datasets

def get_filtered_state(score_matrix, available_datasets, selected_datasets, threshold, loader, model, method):
    """
    Create a centralized filtered state that all components can use consistently.
    Returns filtered data based on current configuration: model+method+k+threshold+dataset_filter
    """
    if not score_matrix:
        return {
            'filtered_score_matrix': {},
            'filtered_heads': [],
            'metrics': {
                'total_heads': 0,
                'matching_heads': 0, 
                'total_datasets': 0,
                'selected_datasets_found': 0,
                'coverage_percentage': 0.0
            },
            'is_filtered': False
        }
    
    # Calculate base metrics (without dataset filtering)
    total_heads_above_threshold = sum(
        1 for data in score_matrix.values() 
        if data['max_score'] >= threshold
    )
    
    total_unique_datasets = calculate_global_deduplicated_count(
        score_matrix, loader, model, method
    )
    
    # Determine if dataset filtering is active
    is_filtered = bool(selected_datasets and available_datasets)
    
    if is_filtered:
        # Apply dataset filtering to get matching heads
        matching_heads = set()
        for dataset_key in selected_datasets:
            if dataset_key in available_datasets:
                for head_info in available_datasets[dataset_key]['heads']:
                    if head_info['score'] >= threshold:
                        matching_heads.add(head_info['head_key'])
        
        # Create filtered score matrix (only heads that match dataset filter)
        filtered_score_matrix = {
            head_key: head_data for head_key, head_data in score_matrix.items()
            if head_key in matching_heads
        }
        
        # Calculate how many selected datasets were found
        datasets_found = set()
        for head_key in matching_heads:
            if head_key in score_matrix:
                head_clusters = score_matrix[head_key].get('clusters', [])
                for cluster in head_clusters:
                    cluster_id = cluster['cluster_id']
                    clustering_method = cluster['clustering_method']
                    display_info = loader.get_cluster_display_info(
                        cluster_id, clustering_method, model, method
                    )
                    description_key = display_info['description'].lower()
                    if description_key in [d for d in selected_datasets]:
                        datasets_found.add(description_key)
        
        selected_datasets_found = len(datasets_found)
        coverage_percentage = (selected_datasets_found / len(selected_datasets) * 100) if selected_datasets else 0.0
        
        metrics = {
            'total_heads': total_heads_above_threshold,
            'matching_heads': len(matching_heads),
            'total_datasets': total_unique_datasets,
            'selected_datasets_found': selected_datasets_found,
            'coverage_percentage': coverage_percentage
        }
        
    else:
        # No dataset filtering - use original data
        filtered_score_matrix = score_matrix
        matching_heads = set(head_key for head_key, data in score_matrix.items() 
                           if data['max_score'] >= threshold)
        
        metrics = {
            'total_heads': total_heads_above_threshold,
            'matching_heads': total_heads_above_threshold,
            'total_datasets': total_unique_datasets, 
            'selected_datasets_found': 0,
            'coverage_percentage': 0.0
        }
    
    return {
        'filtered_score_matrix': filtered_score_matrix,
        'filtered_heads': list(matching_heads),
        'metrics': metrics,
        'is_filtered': is_filtered
    }

def create_attention_head_heatmap(score_matrix: Dict, model: str, method: str) -> go.Figure:
    """Create an interactive heatmap of attention heads."""
    loader, _ = load_data()
    num_layers, num_heads = loader.get_model_head_dimensions(model)
    
    # Prepare data for heatmap
    z_values = []
    hover_text = []
    head_keys = []
    customdata = []  # For tracking head keys in click events
    
    for layer in range(num_layers):
        layer_scores = []
        layer_hover = []
        layer_keys = []
        layer_custom = []
        
        for head in range(num_heads):
            head_key = f"L{layer}H{head}"
            if head_key in score_matrix:
                score = score_matrix[head_key]['max_score']
                clusters = score_matrix[head_key]['clusters']
                # Calculate deduplicated dataset count
                dataset_count = calculate_deduplicated_count(clusters, loader, model, method)
                hover = f"Layer {layer}, Head {head}<br>Max Score: {score:.3f}<br>Datasets: {dataset_count}<br>Click to view details"
            else:
                score = 0.0
                hover = f"Layer {layer}, Head {head}<br>Max Score: 0.000<br>Datasets: 0<br>Click to view details"
            
            layer_scores.append(score)
            layer_hover.append(hover)
            layer_keys.append(head_key)
            layer_custom.append(head_key)  # Store head key for click tracking
        
        z_values.append(layer_scores)
        hover_text.append(layer_hover)
        head_keys.append(layer_keys)
        customdata.append(layer_custom)
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=z_values,
        text=hover_text,
        customdata=customdata,  # Add custom data for click tracking
        hovertemplate='%{text}<extra></extra>',
        colorscale='Viridis',
        colorbar=dict(title="Max Score"),
        x=[f"H{i}" for i in range(num_heads)],
        y=[f"L{i}" for i in range(num_layers)]
    ))
    
    fig.update_layout(
        title=f"Attention Head Scores - {model.upper()}",
        xaxis_title="Head",
        yaxis_title="Layer",
        height=max(400, num_layers * 25),
        width=max(600, num_heads * 30)
    )
    
    return fig, head_keys

def create_dataset_filtered_heatmap(score_matrix: Dict, selected_datasets: List[str], 
                                   available_datasets: Dict, model: str, method: str, score_threshold: float) -> go.Figure:
    """Create an interactive heatmap highlighting heads that contain selected datasets."""
    loader, _ = load_data()
    num_layers, num_heads = loader.get_model_head_dimensions(model)
    
    # Create a mapping of heads that contain selected datasets
    heads_with_selected_datasets = set()
    dataset_head_scores = {}  # {head_key: max_score_for_selected_datasets}
    
    if selected_datasets:
        for dataset_key in selected_datasets:
            if dataset_key in available_datasets:
                for head_info in available_datasets[dataset_key]['heads']:
                    # Only include heads where the dataset score meets the threshold
                    if head_info['score'] >= score_threshold:
                        head_key = head_info['head_key']
                        score = head_info['score']
                        heads_with_selected_datasets.add(head_key)
                        
                        # Track the maximum score for selected datasets in this head
                        if head_key not in dataset_head_scores:
                            dataset_head_scores[head_key] = score
                        else:
                            dataset_head_scores[head_key] = max(dataset_head_scores[head_key], score)
    
    # Prepare data for filtered grid heatmap - maintain original structure but filter content
    z_values = []
    hover_text = []
    head_keys = []
    customdata = []
    
    for layer in range(num_layers):
        layer_scores = []
        layer_hover = []
        layer_keys = []
        layer_custom = []
        
        for head in range(num_heads):
            head_key = f"L{layer}H{head}"
            
            # Check if this head contains selected datasets above threshold
            if head_key in heads_with_selected_datasets and selected_datasets:
                # Show this head with dataset score
                display_score = dataset_head_scores[head_key]
                
                # Get additional info for hover
                original_score = score_matrix.get(head_key, {}).get('max_score', 0)
                clusters = score_matrix.get(head_key, {}).get('clusters', [])
                dataset_count = calculate_deduplicated_count(clusters, loader, model, method)
                
                selected_count = len([d for d in selected_datasets 
                                    if d in available_datasets and 
                                    any(h['head_key'] == head_key for h in available_datasets[d]['heads'])])
                
                hover = (f"Layer {layer}, Head {head}<br>"
                       f"Selected Dataset Score: {display_score:.3f}<br>"
                       f"Original Max Score: {original_score:.3f}<br>"
                       f"Selected Datasets: {selected_count}/{len(selected_datasets)}<br>"
                       f"Total Datasets: {dataset_count}<br>"
                       f"Click to view details")
                
            else:
                # Show this head as 0 (dark cell in colorscale)
                display_score = 0.0
                hover = f"Layer {layer}, Head {head}<br>Filtered out (no selected datasets ≥ {score_threshold})<br>Click to view details"
            
            layer_scores.append(display_score)
            layer_hover.append(hover)
            layer_keys.append(head_key)
            layer_custom.append(head_key)
        
        z_values.append(layer_scores)
        hover_text.append(layer_hover)
        head_keys.append(layer_keys)
        customdata.append(layer_custom)
    
    # Define title suffix for consistent naming
    title_suffix = f" - Filtered by {len(selected_datasets)} Dataset(s)"
    
    # Create filtered heatmap with original structure
    fig = go.Figure(data=go.Heatmap(
        z=z_values,
        text=hover_text,
        customdata=customdata,
        hovertemplate='%{text}<extra></extra>',
        colorscale='Viridis',
        colorbar=dict(title="Score (Selected Datasets)"),
        x=[f"H{i}" for i in range(num_heads)],
        y=[f"L{i}" for i in range(num_layers)]
    ))
    
    # Use original sizing formula
    fig.update_layout(
        title=f"Attention Heads - {model.upper()}{title_suffix} ({len(heads_with_selected_datasets)} Matching Heads)",
        xaxis_title="Head",
        yaxis_title="Layer", 
        height=max(400, num_layers * 25),
        width=max(600, num_heads * 30)
    )
    
    return fig, head_keys

def display_cluster_details(head_key: str, score_matrix: Dict, loader: AttentionDataLoader, 
                            model: str, method: str, selected_datasets: List[str] = None, 
                            available_datasets: Dict = None, is_filtered: bool = False):
    """Display detailed information about datasets for a selected head with filtering context."""
    if head_key not in score_matrix or not score_matrix[head_key]['clusters']:
        st.warning("No datasets found above threshold (0.15) for this head.")
        return
    
    head_data = score_matrix[head_key]
    clusters = head_data['clusters']
    
    # Show filtering context
    if is_filtered and selected_datasets:
        st.subheader(f"Dataset Concepts for {head_key} (Filtered View)")
        st.info(f"🔍 Showing context for selected datasets: {', '.join(selected_datasets[:3])}{' and others...' if len(selected_datasets) > 3 else ''}")
    else:
        st.subheader(f"Dataset Concepts for {head_key}")
    
    st.write(f"**Layer:** {head_data['layer']}, **Head:** {head_data['head']}")
    st.write(f"**Max Score:** {head_data['max_score']:.3f}")
    
    # Collect all dataset data with display info first
    cluster_data = []
    for cluster in clusters:
        cluster_id = cluster['cluster_id']
        clustering_method = cluster['clustering_method']
        score = cluster['score']
        in_cluster = cluster['in_cluster']
        
        # Get rich display information from gemini sessions
        display_info = loader.get_cluster_display_info(
            cluster_id, clustering_method, model, method
        )
        
        cluster_data.append({
            'cluster': cluster,
            'display_info': display_info,
            'score': score
        })
    
    # Deduplicate by description, keeping the highest score for each unique description
    description_to_best_cluster = {}
    for item in cluster_data:
        description = item['display_info']['description'].lower()
        if description not in description_to_best_cluster or item['score'] > description_to_best_cluster[description]['score']:
            description_to_best_cluster[description] = item
    
    # Get deduplicated datasets sorted by score (highest first)
    deduplicated_clusters = sorted(description_to_best_cluster.values(), key=lambda x: x['score'], reverse=True)
    
    # Apply dataset filtering if active
    total_deduplicated_count = len(deduplicated_clusters)
    if is_filtered and selected_datasets:
        # Filter to only show selected datasets
        filtered_clusters = []
        for item in deduplicated_clusters:
            description_key = item['display_info']['description'].lower()
            if description_key in [d.lower() for d in selected_datasets]:
                filtered_clusters.append(item)
        
        deduplicated_clusters = filtered_clusters
    
    # Display dataset count with filtering context
    if is_filtered and selected_datasets:
        st.write(f"**Matching Datasets:** {len(deduplicated_clusters)}/{total_deduplicated_count} from selection ({len(clusters)} total including duplicates)")
    else:
        st.write(f"**Number of Datasets:** {len(deduplicated_clusters)} ({len(clusters)} total including duplicates)")
    
    # Display deduplicated datasets
    for i, item in enumerate(deduplicated_clusters):
        cluster = item['cluster']
        display_info = item['display_info']
        score = item['score']
        
        # All displayed datasets are relevant to current state
        title_prefix = "🎯" if is_filtered else "📊"
        
        # Create an expandable card for each dataset
        with st.expander(
            f"{title_prefix} **{display_info['display_name']}** (Score: {score:.3f})",
            expanded=i < 3  # Expand first 3 by default
        ):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write(f"**Description:** {display_info['description']}")
            
            with col2:
                # Show sample data
                sample_data = display_info['sample_data']
                if sample_data:
                    st.write("**Sample Data:**")
                    
                    if method == "matrix_a":
                        # Show tokens as tags
                        if len(sample_data) > 0:
                            # Create a grid of token tags
                            token_html = " ".join([
                                f'<span style="background-color: #f0f2f6; padding: 2px 6px; border-radius: 3px; margin: 1px; font-size: 0.8em;">{token}</span>'
                                for token in sample_data[:15]
                            ])
                            st.markdown(token_html, unsafe_allow_html=True)
                    
                    else:  # matrix_b
                        # Show pairs as mappings
                        for pair in sample_data:
                            if isinstance(pair, list) and len(pair) == 2:
                                st.write(f"• `{pair[0]}` → `{pair[1]}`")
                else:
                    st.write("*No sample data available*")

def display_dataset_heads_details(selected_datasets: List[str], available_datasets: Dict, 
                                 score_matrix: Dict, loader: AttentionDataLoader, model: str, method: str, score_threshold: float):
    """Display detailed information about selected datasets and their associated heads."""
    if not selected_datasets or not available_datasets:
        st.info("Select datasets from the sidebar to view their attention head associations.")
        return
    
    st.subheader(f"🎯 Dataset-Head Relationships ({len(selected_datasets)} Selected, Threshold ≥ {score_threshold})")
    
    # Create a comprehensive table of all relationships
    all_relationships = []
    
    for dataset_key in selected_datasets:
        if dataset_key not in available_datasets:
            continue
            
        dataset_info = available_datasets[dataset_key]
        display_info = dataset_info['display_info']
        
        for head_info in dataset_info['heads']:
            # Only include heads where the dataset score meets the threshold
            if head_info['score'] >= score_threshold:
                head_key = head_info['head_key']
                
                # Get additional head information from score_matrix
                head_data = score_matrix.get(head_key, {})
                total_datasets = len(head_data.get('clusters', []))
                
                all_relationships.append({
                    'Dataset': display_info['display_name'][:50] + "..." if len(display_info['display_name']) > 50 else display_info['display_name'],
                    'Head': head_key,
                    'Layer': head_info['layer'],
                    'Head_Num': head_info['head'],
                    'Score': head_info['score'],
                    'Total_Datasets': total_datasets,
                    'Full_Dataset_Name': display_info['display_name'],
                    'Description': display_info['description']
                })
    
    if not all_relationships:
        st.warning(f"No relationships found for the selected datasets with scores ≥ {score_threshold}. Try lowering the threshold.")
        return
    
    # Convert to DataFrame for better display and sorting
    df = pd.DataFrame(all_relationships)
    
    # Sort by score (highest first)
    df_sorted = df.sort_values('Score', ascending=False)
    
    # Display summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Relationships", len(df_sorted))
    with col2:
        st.metric("Unique Heads", df_sorted['Head'].nunique())
    with col3:
        st.metric("Avg Score", f"{df_sorted['Score'].mean():.3f}")
    with col4:
        st.metric("Max Score", f"{df_sorted['Score'].max():.3f}")
    
    # Interactive table
    st.subheader("Detailed Relationships")
    
    # Add filters
    col1, col2 = st.columns(2)
    with col1:
        min_val = float(df_sorted['Score'].min())
        max_val = float(df_sorted['Score'].max())
        
        if min_val == max_val:
            # All scores are identical - no need for slider
            st.info(f"All scores are identical: {min_val:.3f}")
            min_score = min_val
        else:
            # Normal case - show slider
            min_score = st.slider("Minimum Score Filter", 
                                min_value=min_val, 
                                max_value=max_val,
                                value=min_val,
                                step=0.01,
                                key="dataset_score_filter")
    with col2:
        selected_layers = st.multiselect("Filter by Layers", 
                                       options=sorted(df_sorted['Layer'].unique()),
                                       default=sorted(df_sorted['Layer'].unique()),
                                       key="dataset_layer_filter")
    
    # Apply filters
    filtered_df = df_sorted[
        (df_sorted['Score'] >= min_score) & 
        (df_sorted['Layer'].isin(selected_layers) if selected_layers else True)
    ]
    
    # Display table
    display_df = filtered_df[['Dataset', 'Head', 'Layer', 'Head_Num', 'Score', 'Total_Datasets']].copy()
    display_df.columns = ['Dataset', 'Head', 'Layer', 'Head #', 'Score', 'Total Datasets']
    
    st.dataframe(
        display_df,
        width='stretch',
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score",
                help="Attention score for this dataset-head pair",
                min_value=0,
                max_value=1,
                format="%.3f"
            ),
            "Total Datasets": st.column_config.NumberColumn(
                "Total Datasets",
                help="Total number of datasets in this head"
            )
        }
    )
    
    # Show top performing heads for selected datasets
    if len(filtered_df) > 0:
        st.subheader("Top Performing Heads")
        top_heads = filtered_df.groupby('Head').agg({
            'Score': 'max',
            'Dataset': 'count',
            'Layer': 'first',
            'Head_Num': 'first'
        }).sort_values('Score', ascending=False).head(10)
        
        top_heads.columns = ['Max Score', 'Dataset Count', 'Layer', 'Head #']
        st.dataframe(top_heads, width='stretch')

def main():
    st.title("🔍 Attention Head Analysis Demo")
    st.markdown("Interactive exploration of attention head patterns across models and grouping methods")
    
    # Load data
    loader, available_data = load_data()
    
    if not available_data:
        st.error("No data found in the output directory. Please check the data path.")
        return
    
    # Sidebar controls
    st.sidebar.header("Configuration")
    
    # Model selection
    available_models = list(available_data.keys())
    selected_model = st.sidebar.selectbox("Select Model", available_models)
    
    if selected_model not in available_data:
        st.error(f"No data found for model: {selected_model}")
        return
    
    # Method selection
    available_methods = list(available_data[selected_model].keys())
    method_labels = {"matrix_a": "Salient Concepts Analysis", "matrix_b": "Word Mapping Functions"}
    selected_method = st.sidebar.selectbox(
        "Select Method", 
        available_methods,
        format_func=lambda x: method_labels.get(x, x)
    )
    
    if selected_method not in available_data[selected_model]:
        st.error(f"No data found for method: {selected_method}")
        return
    
    # K value selection
    available_k = list(available_data[selected_model][selected_method].keys())
    selected_k = st.sidebar.selectbox("Select K Value", available_k)
    
    # Score threshold
    score_threshold = st.sidebar.slider(
        "Score Threshold", 
        min_value=0.0, 
        max_value=1.0, 
        value=0.15, 
        step=0.05,
        help="Only show heads with scores above this threshold"
    )
    
    # Load score matrix for dataset collection
    with st.spinner("Loading attention head data..."):
        score_matrix = loader.get_head_scores_matrix(
            selected_model, selected_method, selected_k, score_threshold
        )
    
    # Dataset selection
    st.sidebar.header("Dataset Filter")
    available_datasets = get_all_available_datasets(score_matrix, loader, selected_model, selected_method)
    
    if available_datasets:
        # Convert dataset keys to display names for the selectbox
        dataset_options = {}
        for dataset_key, dataset_info in available_datasets.items():
            display_name = dataset_info['display_info']['display_name']
            # Truncate long names for the sidebar
            if len(display_name) > 60:
                display_name = display_name[:57] + "..."
            dataset_options[dataset_key] = display_name
        
        # Multi-select for datasets
        # Filter session state to only include valid options and preserve valid selections
        saved_selection = st.session_state.get('dataset_multiselect', [])
        valid_defaults = [d for d in saved_selection if d in dataset_options.keys()]
        
        # Only update session state if there were invalid selections removed
        if len(valid_defaults) != len(saved_selection):
            st.session_state['dataset_multiselect'] = valid_defaults
        
        selected_datasets = st.sidebar.multiselect(
            "Select Datasets to Highlight",
            options=list(dataset_options.keys()),
            format_func=lambda x: dataset_options.get(x, x),
            help="Select one or more datasets to highlight their attention heads",
            key="dataset_multiselect",
            default=valid_defaults
        )
        
        # Clear selection button
        if st.sidebar.button("Clear Dataset Selection", key="clear_datasets"):
            if 'dataset_multiselect' in st.session_state:
                del st.session_state['dataset_multiselect']
            st.rerun()
        
        # Show selection info
        if selected_datasets:
            st.sidebar.success(f"✅ {len(selected_datasets)} dataset(s) selected")
            total_heads = sum(len(available_datasets[d]['heads']) for d in selected_datasets)
            unique_heads = len(set(h['head_key'] for d in selected_datasets 
                                 for h in available_datasets[d]['heads']))
            st.sidebar.info(f"📊 {unique_heads} unique heads involved")
        else:
            st.sidebar.info("💡 Select datasets to filter the heatmap")
    else:
        selected_datasets = []
        st.sidebar.info("No datasets available for current configuration")

    # Calculate filtered state based on ALL configuration parameters
    filtered_state = get_filtered_state(
        score_matrix, available_datasets, selected_datasets, score_threshold, 
        loader, selected_model, selected_method
    )
    
    # Track configuration changes and clear selected head if configuration changed
    current_config = {
        'model': selected_model,
        'method': selected_method, 
        'k': selected_k,
        'threshold': score_threshold
    }
    
    # Check if configuration has changed
    last_config = st.session_state.get('last_config', {})
    if current_config != last_config:
        # Configuration changed, clear selected head only (preserve dataset selection)
        st.session_state['selected_head'] = None
        st.session_state['last_config'] = current_config
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🖱️ Attention Head Heatmap")
        if selected_datasets:
            st.caption(f"Showing {len(selected_datasets)} selected dataset(s) with scores ≥ {score_threshold}. Bright colors = contains selected datasets above threshold.")
        else:
            st.caption("Click on any head to view its dataset details below")
        
        if filtered_state['filtered_score_matrix']:
            # Create heatmap based on filtered state - always use filtered data as single source of truth
            if filtered_state['is_filtered']:
                fig, head_keys = create_dataset_filtered_heatmap(
                    filtered_state['filtered_score_matrix'], selected_datasets, available_datasets, 
                    selected_model, selected_method, score_threshold
                )
                heatmap_key = "filtered_heatmap"
            else:
                fig, head_keys = create_attention_head_heatmap(
                    filtered_state['filtered_score_matrix'], selected_model, selected_method
                )
                heatmap_key = "heatmap"
            
            # Display heatmap and capture click
            selected_points = plotly_events(
                fig,
                click_event=True,
                select_event=False,
                hover_event=False,
                key=heatmap_key,
                override_height=max(400, 25 * len(fig.data[0]['y']) if hasattr(fig.data[0], '__getitem__') else 400),
            )

            # Resolve clicked head from event
            clicked_head = None
            if selected_points:
                pt = selected_points[0]
                # Prefer customdata if present (our head key)
                if 'customdata' in pt and pt['customdata']:
                    clicked_head = pt['customdata']
                else:
                    # Fallback: build from x/y labels
                    x_label = pt.get('x')
                    y_label = pt.get('y')
                    # x like "H3", y like "L12"
                    try:
                        head_idx = int(str(x_label).lstrip('H'))
                        layer_idx = int(str(y_label).lstrip('L'))
                        clicked_head = f"L{layer_idx}H{head_idx}"
                    except Exception:
                        clicked_head = None

            # Persist selected head in session state
            if 'selected_head' not in st.session_state:
                st.session_state['selected_head'] = None

            if clicked_head:
                # Only accept if above threshold when data exists in filtered state
                filtered_score_matrix = filtered_state['filtered_score_matrix']
                if clicked_head in filtered_score_matrix and filtered_score_matrix[clicked_head]['max_score'] >= score_threshold:
                    st.session_state['selected_head'] = clicked_head
                else:
                    st.warning(f"Clicked head {clicked_head} is below threshold ({score_threshold}) or not in filtered data.")
            
            st.subheader("Select Head for Details")

            # Use filtered heads for dropdown options
            heads_above_threshold = filtered_state['filtered_heads']

            selected_head = st.session_state.get('selected_head')
            
            # Always show dropdown with current selection
            current_index = 0
            options = [""] + sorted(heads_above_threshold)
            if selected_head and selected_head in options:
                current_index = options.index(selected_head)
            
            dropdown_head = st.selectbox(
                "Choose an attention head:",
                options,
                index=current_index,
                format_func=lambda x: f"{x} (Score: {filtered_state['filtered_score_matrix'][x]['max_score']:.3f})" if x and x in filtered_state['filtered_score_matrix'] else "Select a head...",
                key=f"head_selectbox_{st.session_state.get('clear_counter', 0)}"
            )
            
            if dropdown_head != selected_head:
                selected_head = dropdown_head
                st.session_state['selected_head'] = selected_head


            if selected_head:
                display_cluster_details(
                    selected_head, filtered_state['filtered_score_matrix'], loader, selected_model, selected_method,
                    selected_datasets, available_datasets, filtered_state['is_filtered']
                )
            elif not heads_above_threshold:
                st.info(f"No heads found above threshold {score_threshold}")
            else:
                st.info("Click a head in the heatmap or select one from the dropdown.")
                
            # Display dataset-head relationships if datasets are selected
            if filtered_state['is_filtered']:
                st.markdown("---")  # Separator
                display_dataset_heads_details(
                    selected_datasets, available_datasets, filtered_state['filtered_score_matrix'], 
                    loader, selected_model, selected_method, score_threshold
                )
        else:
            # Check if this is a Word Mapping configuration with empty data
            if selected_method == "matrix_b":
                st.warning("⚠️ Word Mapping Functions data appears to be empty or incomplete for this configuration.")
                st.info("""
                **Possible reasons:**
                - Word Mapping Functions processing was terminated early
                - No valid attention head scores were generated
                - This model/k combination may not have sufficient data
                
                **Recommendation:** Try Salient Concepts Analysis instead, which typically has more complete data.
                """)
            else:
                st.warning("No data available for the selected configuration.")
                st.info("Try selecting a different model, method, or k-value combination.")
    
    with col2:
        st.subheader("Data Overview")
        
        # Show reactive data summary based on current configuration
        metrics = filtered_state['metrics']
        is_filtered = filtered_state['is_filtered']
        
        if filtered_state['filtered_score_matrix']:
            if is_filtered:
                # Show filtered metrics
                st.metric(
                    "Matching Heads", 
                    metrics['matching_heads'],
                    help=f"Heads containing selected datasets with scores ≥ {score_threshold}"
                )
                st.metric(
                    "Total Available Heads",
                    metrics['total_heads'], 
                    help="All heads above threshold (without dataset filter)"
                )
                st.metric(
                    "Total Available Datasets",
                    metrics['total_datasets'],
                    help="All unique datasets (without dataset filter)"
                )
            else:
                # Show unfiltered metrics
                st.metric("Heads Above Threshold", metrics['total_heads'])
                st.metric("Total Unique Datasets", metrics['total_datasets'])
        else:
            st.metric("Heads Above Threshold", "No data")
            st.metric("Total Unique Datasets", "No data")
            if selected_method == "matrix_b":
                st.error("Word Mapping Functions data issue detected")
                st.caption("This configuration may have incomplete processing")
        
        # Show configuration
        st.subheader("Current Configuration")
        st.write(f"**Model:** {selected_model}")
        st.write(f"**Method:** {method_labels.get(selected_method, selected_method)}")
        st.write(f"**K Value:** {selected_k}")
        st.write(f"**Threshold:** {score_threshold}")
        
        # Show dataset filter information
        if filtered_state['is_filtered'] and selected_datasets:
            st.write(f"**Filtered Datasets:** {len(selected_datasets)} selected")
            
            # Show ALL dataset names (no truncation by count)
            dataset_names = []
            for dataset_key in selected_datasets:
                if dataset_key in available_datasets:
                    display_name = available_datasets[dataset_key]['display_info']['display_name']
                    # Truncate long names for sidebar width only
                    if len(display_name) > 30:
                        display_name = display_name[:27] + "..."
                    dataset_names.append(display_name)
            
            if dataset_names:
                st.write("• " + "\n• ".join(dataset_names))
            
            # Show sample data for ALL datasets (no truncation by count)
            st.write("**Sample Data Preview:**")
            
            for dataset_key in selected_datasets:
                if dataset_key in available_datasets:
                    display_info = available_datasets[dataset_key]['display_info']
                    sample_data = display_info.get('sample_data', [])
                    
                    # Create a compact display for each dataset
                    dataset_display_name = display_info['display_name']
                    if len(dataset_display_name) > 25:
                        dataset_display_name = dataset_display_name[:22] + "..."
                    
                    if sample_data:
                        if selected_method == "matrix_a":
                            # Matrix A: Show tokens as compact tags
                            tokens_to_show = sample_data[:5]  # Show first 5 tokens
                            token_tags = " ".join([f"`{token}`" for token in tokens_to_show])
                            if len(sample_data) > 5:
                                token_tags += " ..."
                            st.write(f"*{dataset_display_name}:* {token_tags}")
                        else:  # matrix_b
                            # Matrix B: Show pairs as compact mappings
                            pairs_to_show = sample_data[:3]  # Show first 3 pairs
                            pair_text = ", ".join([f"`{pair[0]}→{pair[1]}`" if isinstance(pair, list) and len(pair) == 2 else str(pair) for pair in pairs_to_show])
                            if len(sample_data) > 3:
                                pair_text += " ..."
                            st.write(f"*{dataset_display_name}:* {pair_text}")
                    else:
                        st.write(f"*{dataset_display_name}:* No sample data available")
                
        else:
            st.write("**Filtered Datasets:** All datasets available")

if __name__ == "__main__":
    main()
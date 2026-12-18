def test_rejects_missing_required_parameter_at_planning():
    msg = bad([step(1, "load_anndata"), step(2, "pca"), step(3, "neighbors"), step(4, "leiden"),
               step(5, "annotate_cell_types")], pbmc_profile(expression_state="log_normalized"))
    assert "requires parameter 'markers'" in msg
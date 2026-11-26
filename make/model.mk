.PHONY: antlr/acquire antlr/prepare
antlr/acquire: ## Acquire pinned Wheelhouse, ANTLR source and locked build dependencies.
	@$(operator_inputs); pool=$$(choose WHEELHOUSE); proxy=$$(choose PROXY_URL); select_docker; \
	$(HOST_PYTHON) "$(REPOSITORY_ROOT)/make/prepare_antlr.py" acquire --host "$$docker_host" --pool "$$pool" --proxy "$$proxy"

antlr/prepare: ## Build ANTLR offline and retain a private wheel, metadata and receipt.
	@$(operator_inputs); pool=$$(choose WHEELHOUSE); select_docker; \
	$(HOST_PYTHON) "$(REPOSITORY_ROOT)/make/prepare_antlr.py" prepare --host "$$docker_host" --pool "$$pool"

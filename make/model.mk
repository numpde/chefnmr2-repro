.PHONY: antlr/acquire antlr/prepare
antlr/acquire: ## Acquire pinned Wheelhouse, ANTLR source and locked build dependencies.
	@$(operator_inputs); pool=$$(choose WHEELHOUSE); proxy=$$(choose PROXY_URL); select_docker; \
	$(HOST_PYTHON) "$(REPOSITORY_ROOT)/make/prepare_antlr.py" acquire --host "$$docker_host" --pool "$$pool" --proxy "$$proxy"

antlr/prepare: ## Build ANTLR offline and retain a private wheel, metadata and receipt.
	@$(operator_inputs); pool=$$(choose WHEELHOUSE); select_docker; \
	$(HOST_PYTHON) "$(REPOSITORY_ROOT)/make/prepare_antlr.py" prepare --host "$$docker_host" --pool "$$pool"

.PHONY: test/model
test/model: ## Run real inference and SDK batch tests; requires DEPLOYMENT and DOCKER_CONTEXT.
	@$(operator_inputs); deployment=$$(choose DEPLOYMENT '$(DEPLOYMENTS)'); select_docker; \
	$(HOST_PYTHON) "$(REPOSITORY_ROOT)/make/runtime.py" "$@" --host "$$docker_host" --deployment "$$deployment"

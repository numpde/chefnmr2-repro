.PHONY: antlr/acquire antlr/prepare
antlr/acquire: ## Acquire the pinned source archive and complete locked ANTLR backend through NETWORK_INTERFACE.
	@$(provider_inputs); pool=$$(choose WHEELHOUSE); route=$$(choose_network_interface "$$NETWORK_INTERFACE_INPUT" "$$NETWORK_INTERFACE_INPUT_ORIGIN"); \
	exec bash "$(REPOSITORY_ROOT)/make/prepare_antlr.sh" acquire "$$NMR_SELECTED_DOCKER_ENDPOINT" "$$pool" "$$route"
antlr/prepare: ## Reuse or prepare the pinned ANTLR source with the complete offline backend.
	@$(provider_inputs); pool=$$(choose WHEELHOUSE); \
	exec bash "$(REPOSITORY_ROOT)/make/prepare_antlr.sh" prepare "$$NMR_SELECTED_DOCKER_ENDPOINT" "$$pool" none

.PHONY: test/model
test/model: ## Qualify cold/warm inference and ordered SDK batches for the selected deployment and image profile.
	@$(provider_inputs); deployment=$$(choose DEPLOYMENT); profiles=$$($(provider_profiles)); profile=$$(choose PROFILE "$$profiles"); \
	exec bash "$(REPOSITORY_ROOT)/make/model.sh" "$$NMR_SELECTED_DOCKER_ENDPOINT" "$$deployment" "$$profile"

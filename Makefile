# ============================================================
# Dispatcher Makefile (keeps your old commands working)
#
# - Run dataset-specific targets without remembering -f:
#     make triviaqa_full_offline_with_data_load
#     make hotpotqa_full_offline_with_data_load
#
# ============================================================

MAKEFILES_DIR ?= makefiles
TRIVIAQA_MK ?= $(MAKEFILES_DIR)/Makefile.triviaqa
HOTPOTQA_MK ?= $(MAKEFILES_DIR)/Makefile.hotpotqa
NQOPEN_MK   ?= $(MAKEFILES_DIR)/Makefile.nqopen
SQUAD_MK    ?= $(MAKEFILES_DIR)/Makefile.squad

.PHONY: help
help:
	@echo "Common targets:"
	@echo "  make triviaqa_full_offline_with_data_load"
	@echo "  make hotpotqa_full_offline_with_data_load"
	@echo "  make squad_full_offline"
	@echo "  make nqopen_full_offline_with_data_load (requires NQOPEN_CORPUS_TXT)"

# Forward all triviaqa_* targets
triviaqa_%:
	$(MAKE) -f $(TRIVIAQA_MK) $@

# Forward all hotpotqa_* targets
hotpotqa_%:
	$(MAKE) -f $(HOTPOTQA_MK) $@

# Forward all nqopen_* targets
nqopen_%:
	$(MAKE) -f $(NQOPEN_MK) $@

# Forward all squad_* targets
squad_%:
	$(MAKE) -f $(SQUAD_MK) $@

# Shared settings for run_stage1.sh / run_stage2.sh (sourced, not executed).

# (dataset, task) pairs of SurgKnowBench, as evaluated in the paper.
STAGE1_PAIRS=(
  autolaparo:phase_recognition autolaparo:tool_detection
  cataract-101:phase_recognition cataracts:tool_detection
  cholec80:phase_recognition cholec80-CVS:cvs_assessment
  cholect50:tool_detection cholect50:tool_localization cholect50:triplet_detection
  grasp:phase_recognition grasp:tool_detection
  heichole:action_recognition heichole:skill_assessment
  heichole:calot_skill_assessment heichole:dissection_skill_assessment
  heico:phase_recognition multibypass140:phase_recognition
  pitvis:phase_recognition pitvis:tool_detection
)
# SurgKnowBench-Hard pools the three HeiChole skill variants into skill_assessment.
STAGE2_PAIRS=(
  autolaparo:phase_recognition autolaparo:tool_detection
  cataract-101:phase_recognition cataracts:tool_detection
  cholec80:phase_recognition cholec80-CVS:cvs_assessment
  cholect50:tool_detection cholect50:tool_localization cholect50:triplet_detection
  grasp:phase_recognition grasp:tool_detection
  heichole:action_recognition heichole:skill_assessment
  heico:phase_recognition multibypass140:phase_recognition
  pitvis:phase_recognition pitvis:tool_detection
)

agent_config_for() {
  case "$1" in
    claude_haiku_4_5|gpt_4o_mini) echo "configs/agents/$1.yaml" ;;
    *) echo "configs/agents/vllm_$1.yaml" ;;
  esac
}

# CholecT50 tool localization uses each family's native grounding format.
localization_contract_for() {
  case "$1" in
    qwen3_vl_8b_instruct|qwen3_vl_8b_instruct_thinking|qwen3_vl_32b_instruct) echo qwen_grounding ;;
    qwen2_5_vl_7b_instruct|qwen2_5_vl_32b_instruct|qwen2_5_vl_72b_instruct|lingshu_32b) echo qwen25_grounding ;;
    internvl2_5_8b|internvl2_5_26b|internvl2_5_78b|internvl3_14b) echo internvl_grounding ;;
    *) echo "" ;;
  esac
}


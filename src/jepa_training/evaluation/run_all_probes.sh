config_name='probing_10s_ctx'
# config_name='probing_20s_ctx'
path='/nvme_cache/MachineLearningModels/JepaTrainingLarge10sFullAttentionPackingNoGQA_NoUpProj_NoQKVbias_LR_DataPipeImprovements_FbankFix_LayerNormOutFix/model_weights/model_epoch_10_step_40000.safetensors' 

python jepa_training/evaluation/probing.py --config-name=$config_name paths.path_to_model=$path dataset_name=GTZAN
python jepa_training/evaluation/probing.py --config-name=$config_name paths.path_to_model=$path dataset_name=VocalSounds
python jepa_training/evaluation/probing.py --config-name=$config_name paths.path_to_model=$path dataset_name=CochlScene hyperparameters.num_epochs=15
python jepa_training/evaluation/probing.py --config-name=$config_name paths.path_to_model=$path dataset_name=FSD50K hyperparameters.num_epochs=15
python jepa_training/evaluation/probing.py --config-name=$config_name paths.path_to_model=$path dataset_name=MELD

# bird_sound_classifier
classify bird sounds using small CNN and TFLite

Day01: 

- download data (100 sound samples for the birds blackbird, great tit, robin )from xeno-canto API service. 

- create 5 sec sound clips for each specimen
robin        756
great_tit    733
blackbird    470
Name: count, dtype: int64
recordings with clips: 284

- split datasets for validation, training and test
train 198 recordings {'robin': 526, 'great_tit': 505, 'blackbird': 343}
val 43 recordings {'robin': 125, 'great_tit': 102, 'blackbird': 79}
test 43 recordings {'great_tit': 126, 'robin': 105, 'blackbird': 48}

Day02: 


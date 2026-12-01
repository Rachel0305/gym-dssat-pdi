# 215HLA HLA simple-profit reward with weather augmentation

This is a 2K smoke only. Use HLA lowIC, the corrected fixed-width six-weather
scenario bank from 210HLA, and the existing 054/210 safety and action rules.
The only intended methodological change relative to the weather-augmented
210HLA line is the reward: terminal grain yield minus water and nitrogen costs;
remove water- and nitrogen-stress-relief bonuses. Do not start formal 100K
training automatically after the smoke.

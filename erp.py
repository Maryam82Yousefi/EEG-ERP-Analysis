import mne
from mne.datasets import sample
import matplotlib.pyplot as plt


data_path = sample.data_path()
raw_fname = data_path / 'MEG' / 'sample' / 'sample_audvis_raw.fif'
raw = mne.io.read_raw_fif(raw_fname, preload=True)


raw.pick_types(meg=False, eeg=True, stim=True)

raw.filter(l_freq=1.0, h_freq=40.0)


events = mne.find_events(raw, stim_channel='STI 014')
event_id = {'Auditory/Left': 1, 'Visual/Left': 3}


epochs = mne.Epochs(raw, events, event_id, tmin=-0.2, tmax=0.5, 
                    baseline=(-0.2, 0), preload=True)


evoked_auditory = epochs['Auditory/Left'].average()
evoked_visual = epochs['Visual/Left'].average()

print("plotting Auditory ERP...")
evoked_auditory.plot(window_title='Auditory ERP')

print("plotting Visual ERP...")
evoked_visual.plot(window_title='Visual ERP')


mne.viz.plot_compare_evokeds([evoked_auditory, evoked_visual], picks='EEG 021')

plt.show()

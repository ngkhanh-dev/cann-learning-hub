# -*- coding: utf-8 -*-


class RttsRequest:
    """ Real-time TTS request; except for required initialization parameters, all other parameters are optional and use defaults. """

    def __init__(self, text):
        """
            Initialize real-time TTS request.
        :param audio_format:   audio format; see API documentation for details
        :param model_property: property string, language_sampleRate_domain, e.g., chinese_8k_common; see API documentation for details
        """
        self._text = text
        self._command = 'START'
        self._audio_format = 'pcm'
        self._sample_rate = '8000'
        self._property = 'chinese_xiaoyan_common'
        self._speed = 0
        self._pitch = 0
        self._volume = 50
        self._subtitle = ''

    def set_command(self, command):
        self._command = command

    def set_audio_format(self, audio_format):
        self._audio_format = audio_format

    def set_sample_rate(self, sample_rate):
        self._sample_rate = sample_rate

    def set_property(self, property):
        self._property = property

    def set_speed(self, speed):
        self._speed = speed

    def set_pitch(self, pitch):
        self._pitch = pitch

    def set_volume(self, volume):
        self._volume = volume

    def set_subtitle(self, subtitle):
        self._subtitle = subtitle

    def construct_params(self):
        config = dict()
        config['speed'] = self._speed
        config['pitch'] = self._pitch
        config['audio_format'] = self._audio_format
        config['sample_rate'] = self._sample_rate
        config['property'] = self._property
        config['volume'] = self._volume
        if self._subtitle:
            config['subtitle'] = self._subtitle

        params = dict()
        params['command'] = self._command
        params['config'] = config
        params['text'] = self._text
        return params

# -*- coding: utf-8 -*-


class RegisterVoiceRequest:
    """ Voice cloning registration request; parameters other than required initialization arguments may be omitted to use defaults. """
    def __init__(self, data, voice_name):
        """
            Initialize the voice cloning registration request.
        :param text: Text to be synthesized
        """
        self._data = data
        self._voice_name = voice_name
        self._language = 'chinese'

    def set_language(self, language):
        self._language = language

    def construct_params(self):
        config = dict()
        config['voice_name'] = self._voice_name
        config['language'] = self._language
        params = dict()
        params['data'] = self._data
        params['config'] = config
        return params

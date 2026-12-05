# -*- coding: utf-8 -*-

from huaweicloud_sis.bean.vcs_register_voice_request import RegisterVoiceRequest
from huaweicloud_sis.bean.vcs_synthesis_request import VcsSynthesisRequest
from huaweicloud_sis.utils import io_utils
from huaweicloud_sis.bean.sis_config import SisConfig
from huaweicloud_sis.utils.logger_utils import logger
from huaweicloud_sis.auth import aksk_service
from huaweicloud_sis.exception.exceptions import ClientException, ServerException
import json


class VcsClient:
    """ Voice cloning client for registering voices, querying registered voices, and synthesizing speech with registered voices. """
    def __init__(self, ak, sk, region, project_id, service_endpoint=None, sis_config=None):
        """
            Initialize the voice cloning client.
        :param ak:                  Access Key (AK)
        :param sk:                  Secret Key (SK)
        :param region:              Region, e.g., cn-north-4
        :param project_id:          Project ID; see https://support.huaweicloud.com/api-sis/sis_03_0008.html
        :param service_endpoint:    Service endpoint; optional, uses default if omitted
        :param sis_config:          Configuration options including timeouts, proxies, etc.; optional, uses default if omitted.
        """
        self._ak = ak
        self._sk = sk
        self._region = region
        self._project_id = project_id
        if service_endpoint is None:
            self._service_endpoint = 'https://sis-ext.' + region + '.myhuaweicloud.com'
        else:
            self._service_endpoint = service_endpoint
        if sis_config is None:
            self._sis_config = SisConfig()
        else:
            self._sis_config = sis_config

    def register_voice(self, request):
        """
            Register a voice.
        :param request: VCS registration request
        :return: 
        """
        if not isinstance(request, RegisterVoiceRequest):
            logger.error('the parameter in \'register_voice(request)\' should be RegisterVoiceRequest class')
            raise ClientException('the parameter in \'register_voice(request)\' should be RegisterVoiceRequest class')
        url = self._service_endpoint + '/v1/' + self._project_id + '/vcs/voices'
        headers = {'Content-Type': 'application/json'}
        params = request.construct_params()
        result = aksk_service.aksk_connect(self._ak, self._sk, url, headers, params, 'POST', self._sis_config)
        return result

    def synthesis(self, request):
        """
            Synthesize speech.
        :param request: VCS synthesis request
        :return: 
        """
        if not isinstance(request, VcsSynthesisRequest):
            logger.error('the parameter in \'synthesis_voice(request)\' should be VcsSynthesisRequest class')
            raise ClientException('the parameter in \'synthesis_voice(request)\' should be VcsSynthesisRequest class')
        url = self._service_endpoint + '/v1/' + self._project_id + '/vcs/voices/clone'
        headers = {'Content-Type': 'application/json'}
        params = request.construct_params()
        result = aksk_service.aksk_connect(self._ak, self._sk, url, headers, params, 'POST', self._sis_config)
        if 'result' not in result:
            error_msg = 'The result of tts customization is invalid. Result is %s ' % json.dumps(result)
            logger.error(error_msg)
            raise ClientException(error_msg)
        if request.get_saved():
            base_str = result['result']['data']
            io_utils.save_audio_from_base64str(base_str, request.get_saved_path())
            result['is_saved'] = True
            result['saved_path'] = request.get_saved_path()
        return result


    def query_voice_name(self, limit = 10, offset = 0):
        """
            Query the list of available voices.
        """
        currentPageLimit = limit
        currentPageOffset = offset
        if (limit <= 0 or limit > 100):
            currentPageLimit = 100

        if offset < 0:
            currentPageOffset = 0
        url = self._service_endpoint + '/v1/' + self._project_id + '/vcs/voices' + "?limit=" + str(currentPageLimit) + "&offset=" + str(currentPageOffset)
        result = aksk_service.aksk_connect(self._ak, self._sk, url, None, None, 'GET', self._sis_config)
        return result


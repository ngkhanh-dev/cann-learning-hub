# -*- coding: utf-8 -*-

from huaweicloud_sis.auth import aksk_service
from huaweicloud_sis.bean.pa_request import PaAudioRequest
from huaweicloud_sis.bean.pa_request import PaVideoRequest
from huaweicloud_sis.utils.logger_utils import logger
from huaweicloud_sis.exception.exceptions import ClientException
from huaweicloud_sis.bean.sis_config import SisConfig


class PaClient:
    """ Pronunciation assessment client """

    def __init__(self, ak, sk, region, project_id, service_endpoint=None, sis_config=None):
        """
            Initialize the pronunciation assessment client.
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

    def assessment_audio(self, request):
        """
            Audio pronunciation assessment API
        :param request: Audio pronunciation assessment request
        :return: Response result in JSON format
        """
        if not isinstance(request, PaAudioRequest):
            error_msg = 'the parameter in \'assessment_audio(request)\' should be PaAudioRequest class'
            logger.error(error_msg)
            raise ClientException(error_msg)
        url = self._service_endpoint + '/v1/' + self._project_id + '/assessment/audio'
        params = request.construct_params()
        headers = {'Content-Type': 'application/json'}
        result = aksk_service.aksk_connect(self._ak, self._sk, url, headers, params, 'POST', self._sis_config)
        return result

    def assessment_video(self, request):
        """
            Multimodal pronunciation assessment API
        :param request: Multimodal pronunciation assessment request
        :return: Response result in JSON format
        """
        if not isinstance(request, PaVideoRequest):
            error_msg = 'the parameter in \'assessment_video(request)\' should be PaVideoRequest class'
            logger.error(error_msg)
            raise ClientException(error_msg)
        url = self._service_endpoint + '/v1/' + self._project_id + '/assessment/video'
        headers = {'Content-Type': 'application/json'}
        params = request.construct_parameter()
        result = aksk_service.aksk_connect(self._ak, self._sk, url, headers, params, 'POST', self._sis_config)
        return result

# -*- coding: utf-8 -*-

from huaweicloud_sis.auth import aksk_service
from huaweicloud_sis.bean.asr_request import AsrCustomLongRequest
from huaweicloud_sis.bean.asr_request import AsrCustomShortRequest
from huaweicloud_sis.utils.logger_utils import logger
from huaweicloud_sis.exception.exceptions import ClientException
from huaweicloud_sis.bean.sis_config import SisConfig
from huaweicloud_sis.client.rasr_client import RasrClient


class AsrCustomizationClient:
    """ Speech recognition client """
    def __init__(self, ak, sk, region, project_id, service_endpoint=None, sis_config=None):
        """
            Initialize the speech recognition client.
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

    def get_short_response(self, request, headers=None):
        """
            Short-audio sentence recognition API
        :param request: Short-audio sentence recognition request (AsrCustomShortRequest)
        :return: Short-audio sentence recognition response in JSON format
        """
        if not isinstance(request, AsrCustomShortRequest):
            error_msg = 'the parameter in \'get_short_response(request)\' should be AsrCustomShortRequest class'
            logger.error(error_msg)
            raise ClientException(error_msg)
        url = self._service_endpoint + '/v1/' + self._project_id + '/asr/short-audio'
        params = request.construct_params()
        if headers is None:
            headers = {'Content-Type': 'application/json'}
        result = aksk_service.aksk_connect(self._ak, self._sk, url, headers, params, 'POST', self._sis_config)
        return result

    def submit_job(self, request, headers=None):
        """
            Long-audio recording file recognition job submission API
        :param request: Long-audio file recognition request
        :return: job_id
        """
        if not isinstance(request, AsrCustomLongRequest):
            error_msg = 'the parameter in \'submit_job(request)\' should be AsrCustomLongRequest class'
            logger.error(error_msg)
            raise ClientException(error_msg)
        url = self._service_endpoint + '/v1/' + self._project_id + '/asr/transcriber/jobs'
        if headers is None:
            headers = {'Content-Type': 'application/json'}
        params = request.construct_parameter()
        result = aksk_service.aksk_connect(self._ak, self._sk, url, headers, params, 'POST', self._sis_config)
        if 'job_id' not in result:
            error_msg = 'The result of long audio transcription doesn\'t contain key job_id, result is ' % result
            logger.error(error_msg)
            raise ClientException(error_msg)
        return result['job_id']

    def get_long_response(self, job_id):
        """
            Long-audio recording file recognition status query API
        :param job_id: job_id
        :return: Query result in JSON format
        """
        url = self._service_endpoint + '/v1/' + self._project_id + '/asr/transcriber/jobs/' + job_id
        result = aksk_service.aksk_connect(self._ak, self._sk, url, None, None, 'GET', self._sis_config)
        return result


class SasrWebsocketClient(RasrClient):
    def __init__(self, user_name=None, password=None, domain_name=None, region=None, project_id=None, callback=None,
                 config=SisConfig(), service_endpoint=None, token_url=None, retry_sleep_time=1, ak=None, sk=None,
                 use_aksk=False):
        super().__init__(user_name, password, domain_name, region, project_id, callback, config, service_endpoint,
                         token_url, retry_sleep_time, ak, sk, use_aksk)
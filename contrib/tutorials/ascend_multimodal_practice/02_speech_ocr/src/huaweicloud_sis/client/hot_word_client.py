# -*- coding: utf-8 -*-

from huaweicloud_sis.bean.hot_word_request import HotWordRequest
from huaweicloud_sis.bean.sis_config import SisConfig
from huaweicloud_sis.utils.logger_utils import logger
from huaweicloud_sis.auth import aksk_service
from huaweicloud_sis.exception.exceptions import ClientException, ServerException
import json


class HotWordClient:
    """ Hotword client for creating, updating, listing, querying, and deleting hotword vocabularies. """
    def __init__(self, ak, sk, region, project_id, service_endpoint=None, sis_config=None):
        """
            Initialize the hotword client.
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

    def create(self, request):
        """
            Create a hotword vocabulary.
        :param request: Hotword vocabulary request
        :return: Hotword vocabulary ID
        """
        if not isinstance(request, HotWordRequest):
            logger.error('the parameter in \'create_hot_word(request)\' should be HotWordRequest class')
            raise ClientException('the parameter in \'create_hot_word(request)\' should be HotWordRequest class')
        url = self._service_endpoint + '/v1/' + self._project_id + '/asr/vocabularies'
        headers = {'Content-Type': 'application/json'}
        params = request.construct_params()
        result = aksk_service.aksk_connect(self._ak, self._sk, url, headers, params, 'POST', self._sis_config)
        return result

    def update(self, request, vocabulary_id):
        """
            Update a hotword vocabulary.
        :param request: Hotword vocabulary request
        :param vocabulary_id: Hotword vocabulary ID; ensure the vocabulary already exists before updating
        :return: Hotword vocabulary ID
        """
        if not isinstance(request, HotWordRequest):
            logger.error('the parameter in \'update_hot_word(request)\' should be HotWordRequest class')
            raise ClientException('the parameter in \'update_hot_word(request)\' should be HotWordRequest class')
        url = self._service_endpoint + '/v1/' + self._project_id + '/asr/vocabularies/' + vocabulary_id
        headers = {'Content-Type': 'application/json'}
        params = request.construct_params()
        result = aksk_service.aksk_connect(self._ak, self._sk, url, headers, params, 'PUT', self._sis_config)
        return result

    def query_list(self):
        """
            Query the list of hotword vocabularies.
        :return: Hotword vocabulary list information
        """
        url = self._service_endpoint + '/v1/' + self._project_id + '/asr/vocabularies'
        result = aksk_service.aksk_connect(self._ak, self._sk, url, None, None, 'GET', self._sis_config)
        return result

    def query_by_vocabulary_id(self, vocabulary_id):
        """
            Query hotword vocabulary details by vocabulary_id.
        :param vocabulary_id: Hotword vocabulary ID; ensure it exists before querying.
        :return: Hotword vocabulary details
        """
        url = self._service_endpoint + '/v1/' + self._project_id + '/asr/vocabularies/' + vocabulary_id
        result = aksk_service.aksk_connect(self._ak, self._sk, url, None, None, 'GET', self._sis_config)
        return result

    def delete(self, vocabulary_id):
        """
            Delete the specified hotword vocabulary by vocabulary_id.
        :param vocabulary_id: Hotword vocabulary ID; ensure it exists before deleting.
        :return: Empty result on successful deletion; error_code and error_msg on failure
        """
        url = self._service_endpoint + '/v1/' + self._project_id + '/asr/vocabularies/' + vocabulary_id
        result = aksk_service.aksk_connect(self._ak, self._sk, url, None, None, 'DELETE', self._sis_config)
        if result is None:
            return result
        result_text = result.text
        return json.loads(result_text)

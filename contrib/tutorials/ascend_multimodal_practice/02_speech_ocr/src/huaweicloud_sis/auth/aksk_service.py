# -*- coding: utf-8 -*-

import json
from huaweicloud_sis.auth import signer
from huaweicloud_sis.bean.sis_config import SisConfig
from huaweicloud_sis.utils import http_utils
from huaweicloud_sis.exception.exceptions import ClientException
from huaweicloud_sis.utils.logger_utils import logger


def get_signed_headers(ak, sk, url, headers, params, http_method):
    """
        Obtain signed headers based on ak, sk, and request information.
    @:return signed headers
    """
    sig = signer.Signer()
    sig.Key = ak
    sig.Secret = sk
    if params is None:
        body = ''
    else:
        body = params
        if isinstance(params, dict):
            body = json.dumps(params)
    r = signer.HttpRequest(http_method, url, headers, body)
    sig.Sign(r)
    return r.headers


def aksk_connect(ak, sk, url, headers, params, http_method, config=None):
    """
        Return JSON response for the given URL.
    :param ak:  ak
    :param sk:  sk
    :param url: full request URL
    :param headers: request headers, dict
    :param params:  request parameters, dict
    :param http_method: HTTP method, 'POST' or 'GET'; others will raise an error
    :param config: SisConfig(), configures timeouts and proxy
    :return: HTTP response parsed as JSON
    """
    sis_config = config
    if sis_config is None:
        sis_config = SisConfig()
    if not isinstance(sis_config, SisConfig):
        error_msg = 'the param \'config\' in aksk_connect must be SisConfig class'
        logger.error(error_msg)
        raise ClientException(error_msg)
    signed_headers = get_signed_headers(ak, sk, url, headers, params, http_method)
    time_out = (sis_config.get_connect_timeout(), sis_config.get_read_timeout())
    resp = http_utils.http_connect(url, signed_headers, params, http_method, time_out, sis_config.get_proxy(),
                                   sis_config.get_certificate_check())
    json_result = http_utils.parse_resp(resp)
    if resp is not None:
        resp.close()
    return json_result

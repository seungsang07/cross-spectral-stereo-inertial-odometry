"""Tell whether a cross-spectral matcher is already serving, without registering a ROS node."""

import rosgraph
import rosservice

MATCH_SERVICE = "/match_cross_spectral_pair"


def live_matcher_uri(service=MATCH_SERVICE):
    """Return the URI of a server that currently answers `service`, or None.

    Only a master lookup and a TCPROS probe are used, so this is safe to call before
    rospy.init_node(). That matters for the matcher itself: registering a second node under the
    running matcher's name would make the master shut the running one down.

    A matcher that died without unregistering leaves a stale entry on the master. The probe (the
    same header exchange `rosservice info` does) tells that apart from a server that answers.
    """
    try:
        uri = rosgraph.Master("/oddeye_matcher_probe").lookupService(service)
    except Exception:  # not registered, or no master yet
        return None
    try:
        rosservice.get_service_headers(service, uri)
    except Exception:
        return None
    return uri

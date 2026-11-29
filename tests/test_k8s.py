from pathlib import Path
import yaml


ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "k8s" / "deployment.yaml", encoding="utf-8") as f:
    deployment = yaml.safe_load(f)

with open(ROOT / "k8s" / "service.yaml", encoding="utf-8") as f:
    service = yaml.safe_load(f)


def test_deployment_replicas_and_name():
    assert deployment["spec"]["replicas"] == 4
    assert deployment["metadata"]["name"] == "mp105-api"


def test_service_name():
    assert service["metadata"]["name"] == "mp105-svc"


def test_container_image_and_port():
    container = deployment["spec"]["template"]["spec"]["containers"][0]

    assert container["image"] == "mp105-api:1.0"
    assert container["ports"][0]["containerPort"] == 8000


def test_service_ports():
    port = service["spec"]["ports"][0]

    assert port["port"] == 80
    assert port["targetPort"] == 8000


def test_health_probes():
    container = deployment["spec"]["template"]["spec"]["containers"][0]

    readiness = container["readinessProbe"]
    liveness = container["livenessProbe"]

    assert readiness["httpGet"]["path"] == "/health"
    assert liveness["httpGet"]["path"] == "/health"


def test_liveness_delay_is_greater():
    container = deployment["spec"]["template"]["spec"]["containers"][0]

    readiness_delay = container["readinessProbe"]["initialDelaySeconds"]
    liveness_delay = container["livenessProbe"]["initialDelaySeconds"]

    assert liveness_delay > readiness_delay


def test_service_selector_matches_pod_labels():
    pod_labels = deployment["spec"]["template"]["metadata"]["labels"]
    service_selector = service["spec"]["selector"]

    assert service_selector == pod_labels

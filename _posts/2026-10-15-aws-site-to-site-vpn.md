---
date: 2026-10-15 00:00:00
layout: post
title: "AWS Site-to-Site VPN Routing and Failover"
type: concept
category: DevOps
tags:
  - AWS
  - VPN
  - BGP
  - FortiGate
  - DevOps
author: pyy0715
---

## Introduction

최근 여러 가맹점 및 파트너사와 네트워크 연동을 진행하면서 AWS Direct Connect(DX)와 Site-to-Site VPN을 사용하게 되었습니다.

Direct Connect에서는 Virtual Interface(VIF)를 생성할 때 BGP를 설정합니다. 반면 Site-to-Site VPN에서는 라우팅 방식을 Static과 Dynamic(BGP) 중에서 선택할 수 있습니다.

가령 EC2 인스턴스에서 파트너사의 API를 호출한다고 가정해 보겠습니다. 파트너사에서 전달받은 IP 대역이 하나이고 앞으로도 변경될 일이 없다면 정적 라우팅으로 충분하지 않을까 싶었습니다. 그런데 이런 경우에도 AWS에서는 왜 BGP 사용을 권장할까요?

이 부분을 다시 생각해 보게 된 계기는 Slack 또는 이메일로 오는 AWS Health 이벤트였습니다. VPN 설정을 변경한 적이 없는데도 AWS에서 터널 엔드포인트를 교체했다는 알림을 종종 받았습니다. 교체하는 동안 다른 한쪽 터널은 정상적으로 동작했다고 합니다.

AWS에서는 왜 이렇게 자주 터널 엔드포인트를 교체하는 걸까요? 그리고 터널 하나가 정상이었다면 교체하는 동안에도 EC2 인스턴스에서 파트너사 API를 호출하고 응답까지 받을 수 있었을까요?

## Border Gateway Protocol

파트너사와 BGP로 연동할 때는 통신할 IP 대역 외에 ASN이라는 정보가 하나 더 필요합니다.

하나의 조직이 공통된 라우팅 정책으로 관리하는 네트워크의 집합을 AS(Autonomous System, 자율 시스템)라고 합니다. 예를 들어 본사와 여러 지사가 서로 다른 IP 대역을 사용하더라도 하나의 AS에 속할 수 있습니다. 각 AS를 식별하는 번호가 ASN(Autonomous System Number)입니다.

BGP(Border Gateway Protocol)는 AS 간에 특정 IP 대역으로 가는 경로 정보를 교환하는 라우팅 프로토콜입니다. 서로 다른 AS에 속한 라우터 간에 BGP 세션을 맺는 경우를 eBGP(External BGP), 동일한 AS 내부에서 맺는 경우를 iBGP(Internal BGP)라고 합니다. 본 글에서 다룰 온프레미스와 AWS 간의 연결은 eBGP에 해당합니다.

> **VPN을 연결할 때마다 ASN을 발급받아야 할까요?**
>
> IP 주소와 마찬가지로 ASN에도 공인 ASN과 사설 ASN이 있습니다. 공인 ASN은 전 세계적으로 유일하지만 사설 ASN은 독립된 네트워크에서 재사용할 수 있습니다. 온프레미스와 AWS 간에 사설망의 경로만 교환한다면 별도로 공인 ASN을 발급받을 필요가 없습니다. [RFC 6996](https://www.rfc-editor.org/rfc/rfc6996.html)에서 사설 ASN으로 예약한 범위는 `64512`부터 `65534`까지, `4200000000`부터 `4294967294`까지입니다.

앞서 예로 든 파트너사와 AWS가 각각 아래와 같은 사설 ASN과 IP 대역을 사용한다고 가정하겠습니다.

| 구분 | ASN | CIDR |
| --- | --- | --- |
| 파트너사 | `65000` | `192.168.10.0/24` |
| AWS | `64512` | `10.0.0.0/16` |

파트너사의 라우터는 AWS에 `192.168.10.0/24` 대역으로 가는 패킷을 자신에게 전달하면 된다고 알려줍니다. 이를 **경로 광고(Route Advertisement)**라고 합니다. 반대로 AWS는 파트너사 라우터에 VPC 대역인 `10.0.0.0/16`을 광고합니다.

이때 경로 정보에는 목적지까지 거치는 AS의 목록인 `AS_PATH`가 포함됩니다. 예를 들어 파트너사 라우터가 AWS로부터 학습한 `10.0.0.0/16`의 `AS_PATH`에는 AWS 측 ASN인 `64512`가 들어갑니다. 만약 자신의 ASN인 `65000`이 포함되어 있다면 이미 자신의 AS를 거친 경로이므로 라우팅 루프를 방지하기 위해 기본적으로 경로 선택 대상에서 제외합니다.

## Architecture

Site-to-Site VPN에서는 위 경로 정보를 교환할 BGP 세션을 IPsec 터널 위에 구성합니다. 여기서는 파트너사가 VPN 장비로 FortiGate 한 대를 사용한다고 가정하겠습니다.

![온프레미스의 Customer Gateway 장비와 서로 다른 가용 영역에 위치한 AWS 터널 엔드포인트 사이의 IPsec 터널 두 개](https://d2908q01vomqb2.cloudfront.net/2a459380709e2fe4ac2dae5733c73225ff6cfee1/2026/06/30/sts01.png)
*AWS Site-to-Site VPN의 IPsec 터널 구성 \| [AWS 기술 블로그](https://aws.amazon.com/ko/blogs/tech/aws-s2s-vpn-zero-downtime-operation/)*

위 그림 왼쪽의 Customer Gateway는 온프레미스 측 VPN 장비를 의미합니다. 예시에서는 FortiGate의 LAN 인터페이스를 파트너사 내부 스위치에, WAN 인터페이스를 인터넷 회선에 연결합니다.

VPN Connection을 하나 생성하면 AWS는 서로 다른 가용 영역(AZ)에 터널 엔드포인트를 하나씩 할당합니다. FortiGate는 하나의 인터넷 회선을 통해 각 엔드포인트와 IPsec 터널을 맺을 수 있습니다. 다만 해당 회선에 장애가 발생하면 두 터널 모두 사용할 수 없습니다.

### Customer Gateway

AWS 콘솔에서 생성하는 Customer Gateway(CGW)는 온프레미스 측 VPN 장비의 IP와 ASN 등의 정보를 담고 있는 리소스입니다.

인터넷을 통해 VPN을 연결하고 PSK(Pre-Shared Key)로 인증하는 경우 FortiGate의 WAN 인터페이스에 할당된 고정 공인 IP를 입력합니다. FortiGate가 NAT 장비 뒤에서 사설 IP를 사용한다면 NAT 장비의 공인 IP를 입력하고 NAT-T(NAT Traversal)를 사용합니다.

BGP ASN에는 앞서 파트너사 측에 지정한 `65000`을 입력합니다. FortiGate에서 설정하는 Local AS는 `65000`, Remote AS는 AWS 측 ASN인 `64512`입니다.

### VPN Connection

AWS 측에는 Virtual Private Gateway(VGW) 또는 Transit Gateway(TGW)를 구성합니다. 여기서는 하나의 VPC에 VGW를 연결하고 ASN은 VGW의 기본값인 `64512`를 사용합니다. 여러 VPC와 온프레미스 간의 라우팅을 TGW에서 관리한다면 VPN도 TGW에 연결합니다.

> Site-to-Site VPN Concentrator를 이용하면 여러 지점의 VPN Connection이 하나의 TGW Attachment를 공유할 수 있습니다. 지점별로 VPN Connection과 두 개의 터널은 그대로 유지하며 라우팅 방식은 BGP만 지원합니다.

앞서 생성한 CGW와 VGW를 선택하고 VPN Connection을 생성합니다. 이때 선택한 라우팅 방식은 두 터널에 동일하게 적용됩니다.

`Download configuration`을 통해 FortiGate 설정 파일을 받아보면 각 터널에 Outside IP와 Inside IP가 있습니다.

Outside IP는 인터넷을 통해 IPsec 터널을 맺을 때 사용하는 IP입니다. FortiGate의 Remote Gateway에는 AWS 측 Outside IP를 입력하고, 인증에 사용할 PSK도 터널별로 설정합니다.

Inside IP는 터널 내부에서 FortiGate와 AWS가 각각 사용하는 IP입니다. BGP를 사용하는 경우 FortiGate에서 각 터널의 AWS 측 Inside IP를 BGP Neighbor로 등록합니다. 즉 FortiGate 한 대와 VGW 하나를 연결하더라도 BGP 세션은 두 개가 맺어집니다.

## Tunnel Endpoint Replacement

설정 파일에서 확인한 Outside IP는 AWS Health 이벤트에도 등장합니다. 아래는 Slack으로 받은 `AWS_VPN_REDUNDANCY_LOSS` 알림 두 건을 예시로 재구성한 내용입니다. VPN Connection ID와 IP는 임의로 변경했습니다.

| VPN Connection | Tunnel Outside IP |
| --- | --- |
| `vpn-aaaaaaaa` | `203.0.113.10` |
| `vpn-bbbbbbbb` | `203.0.113.20` |

같은 스레드에 연달아 올라온 알림이지만 VPN Connection ID를 보면 서로 다른 연결에 대한 알림입니다. 가맹점이나 파트너사별로 VPN을 구성했다면 여러 연결에서 한 번씩만 교체해도 비슷한 알림을 여러 번 받게 됩니다. 각각의 연결에서 어느 터널을 교체했는지는 Outside IP로 구분할 수 있습니다.

두 알림에는 공통으로 아래 문구가 포함되어 있었습니다.

> Connectivity on the second tunnel was not affected during this time. Both tunnels are now operating normally.

여기서 `REDUNDANCY_LOSS`는 한쪽 터널의 엔드포인트를 교체하는 동안 다른 한쪽만 사용할 수 있었다는 의미입니다. AWS Health는 엔드포인트 교체가 완료된 후 알림을 발송합니다. 이중화가 일시적으로 해제되었다는 알림에 현재 두 터널 모두 정상이라는 문구가 함께 들어가는 이유입니다.

[공식 문서](https://docs.aws.amazon.com/vpn/latest/s2svpn/endpoint-replacements.html)에 따르면 AWS는 소프트웨어 패치를 적용하거나 기존 하드웨어의 운영을 종료할 때 터널 엔드포인트를 교체합니다. 모니터링 과정에서 엔드포인트에 이상을 감지한 경우에도 교체합니다. 위 두 건의 경우 `AWS Initiated`로 표시되어 있어 AWS가 교체를 시작했다는 점까지는 알 수 있지만 구체적인 사유는 알 수 없습니다.

그렇다면 다른 한쪽 터널이 정상적으로 동작했다는 문구만으로 API 호출도 성공했다고 볼 수 있을까요? EC2 인스턴스에서 파트너사로 보낸 요청과 그 응답이 각각 어떤 경로를 거치는지 살펴보겠습니다.

## Routing

EC2 인스턴스(`10.0.1.10`)에서 파트너사 API 서버(`192.168.10.20`)의 443 포트로 요청을 보낸다고 가정하겠습니다. API 서버의 기본 게이트웨이는 FortiGate이고, 보안 그룹과 방화벽 정책은 해당 통신을 허용합니다.

우선 EC2 인스턴스가 속한 서브넷의 라우팅 테이블에 아래와 같은 경로가 필요합니다.

| Destination | Target |
| --- | --- |
| `10.0.0.0/16` | local |
| `192.168.10.0/24` | vgw-xxxxxxxx |

라우팅 테이블에는 VGW만 지정되어 있습니다. 그렇다면 **두 개의 터널 중 어떤 터널을 사용할지는 어디서 결정할까요?**

요청을 보낼 때는 VGW가 `192.168.10.0/24`로 가는 경로를 선택합니다. 응답이 돌아올 때는 파트너사의 FortiGate가 `10.0.0.0/16`으로 가는 경로를 선택합니다. 이때 요청과 응답이 서로 다른 터널을 경유할 수 있습니다. 이를 비대칭 라우팅(Asymmetric Routing)이라고 합니다.

이후 예시에서는 비대칭 라우팅을 허용하고 FortiGate가 라우팅 테이블에 따라 응답을 전달한다고 가정합니다.

### Static Routing

정적 라우팅을 사용하는 경우 VPN Connection에 파트너사 대역인 `192.168.10.0/24`를 등록합니다. VPC 라우팅 테이블에서 Route Propagation을 활성화하면 VGW가 해당 경로를 위와 같이 라우팅 테이블에 전파합니다.

FortiGate에서는 VPC 대역을 목적지로 하는 정적 경로를 터널별로 추가합니다. 예를 들어 아래와 같이 Administrative Distance를 다르게 설정하면 값이 작은 Tunnel 1의 경로를 우선 사용합니다.

| Destination | Interface | Distance |
| --- | --- | --- |
| `10.0.0.0/16` | Tunnel 1 | 10 |
| `10.0.0.0/16` | Tunnel 2 | 20 |

### Dynamic Routing

BGP를 사용하는 경우 FortiGate는 두 BGP 세션을 통해 `192.168.10.0/24`를 VGW에 광고합니다. VGW가 학습한 경로는 정적 라우팅에서와 마찬가지로 Route Propagation을 통해 VPC 라우팅 테이블에 반영할 수 있습니다.

이번에는 FortiGate가 VGW로부터 학습한 경로를 살펴보겠습니다. 각 터널의 AWS 측 Inside IP가 `169.254.10.1`, `169.254.20.1`이라면 아래와 같이 동일한 목적지에 대해 두 개의 경로가 존재합니다.

| Network | Next Hop | AS_PATH |
| --- | --- | --- |
| `10.0.0.0/16` | `169.254.10.1` | `64512` |
| `10.0.0.0/16` | `169.254.20.1` | `64512` |

두 경로 모두 같은 AS를 거치지만 패킷을 전달할 다음 홉(Next Hop)은 다릅니다. 첫 번째 경로를 선택하면 Tunnel 1을, 두 번째 경로를 선택하면 Tunnel 2를 사용합니다.

{% include collapse.html title="파트너사의 IP 대역이 추가되는 경우" %}

파트너사에 `192.168.20.0/24` 대역이 추가되더라도 기존 VPN Connection을 그대로 사용할 수 있습니다. 정적 라우팅을 사용한다면 VPN Connection에 해당 대역을 등록합니다. BGP를 사용한다면 FortiGate가 새 대역을 광고하도록 설정합니다. IPsec Phase 2에서 통신할 대역을 지정했다면 양쪽 설정에 새 대역이 포함되는지도 확인합니다.

{% include collapse.html end=true %}

{% include collapse.html title="DX와 VPN을 함께 사용하는 경우" %}

동일한 VGW가 DX와 VPN을 통해 `192.168.10.0/24`를 BGP로 학습했다면 VGW는 DX 경로를 우선합니다. 이때 VPN을 통해 `192.168.10.0/25`를 추가로 광고하면 파트너사 API 서버(`192.168.10.20`)로 향하는 트래픽은 VPN을 사용합니다. Longest Prefix Match에 의해 `/24`보다 구체적인 `/25` 경로를 먼저 선택하기 때문입니다.

{% include collapse.html end=true %}

정적 라우팅과 BGP 모두 FortiGate에 VPC로 가는 경로를 두 개씩 구성했습니다. AWS에서 Tunnel 1의 엔드포인트를 교체할 때 FortiGate는 언제부터 Tunnel 2로 응답을 보내게 될까요?

## Failover

### Tunnel Endpoint Maintenance

AWS는 유지보수 시 하나의 VPN Connection에서 터널 엔드포인트를 한 번에 하나씩 교체합니다. 앞서 살펴본 API 요청과 응답이 모두 Tunnel 1을 사용하는 상황에서 AWS가 Tunnel 1을 교체한다고 가정하겠습니다.

아래 두 그림에서 파란색 화살표는 파트너사에서 VPC로 향하는 트래픽으로, 위 예시에서는 API 서버의 응답에 해당합니다. 그림에서는 VPC 대역으로 `10.1.1.0/24`를 사용합니다.

![AWS에서 Tunnel 1을 교체하는 동안 온프레미스 장비가 Tunnel 1로 패킷을 전송하는 경우](https://d2908q01vomqb2.cloudfront.net/2a459380709e2fe4ac2dae5733c73225ff6cfee1/2026/06/30/sts02.png)
*정적 라우팅 환경에서 터널 교체 시 발생하는 Blackhole \| [AWS 기술 블로그](https://aws.amazon.com/ko/blogs/tech/aws-s2s-vpn-zero-downtime-operation/)*

정적 라우팅을 사용하더라도 AWS는 교체 전에 파트너사로 향하는 트래픽을 Tunnel 2로 전환할 수 있습니다. 이때 EC2 인스턴스의 요청이 Tunnel 2를 통해 API 서버에 도달하더라도 응답이 돌아오지 않을 수 있습니다.

앞서 FortiGate에서 Tunnel 1의 Distance를 10, Tunnel 2를 20으로 설정했습니다. VGW가 요청을 보낼 터널을 변경해도 FortiGate의 정적 경로는 그대로입니다. 따라서 Tunnel 1이 내려간 뒤에도 FortiGate가 해당 경로를 계속 사용하면 API 서버의 응답 패킷은 유실됩니다.

DPD(Dead Peer Detection) 등으로 장애를 감지했을 때 Tunnel 1의 경로를 제거하도록 구성했다면 그 시점부터 FortiGate는 Tunnel 2로 응답을 보냅니다.

![AWS가 BGP MED를 변경하여 터널 교체 전에 온프레미스 장비가 Tunnel 2를 선택하는 과정](https://d2908q01vomqb2.cloudfront.net/2a459380709e2fe4ac2dae5733c73225ff6cfee1/2026/06/30/sts03.png)
*BGP의 MED를 이용한 터널 교체 전 경로 변경 \| [AWS 기술 블로그](https://aws.amazon.com/ko/blogs/tech/aws-s2s-vpn-zero-downtime-operation/)*

위 그림은 BGP를 사용하는 경우입니다. 앞서 FortiGate가 학습한 두 경로는 목적지 대역과 `AS_PATH`가 동일했습니다. 이때 경로 선택에 사용하는 BGP 속성 중 하나가 MED(Multi-Exit Discriminator)입니다.

AWS는 Tunnel 1을 교체하기 전에 Tunnel 2를 통해 광고하는 경로의 [MED 값](https://docs.aws.amazon.com/vpn/latest/s2svpn/routing-vpn-tunnel-updates.html)을 Tunnel 1보다 낮게 설정합니다. 다른 조건이 동일하다면 FortiGate는 MED 값이 낮은 경로를 선택합니다. 즉 **Tunnel 1이 아직 UP인 상태에서 VPC로 가는 Next Hop이 `169.254.10.1`에서 `169.254.20.1`로 변경됩니다.**

단, FortiGate의 BGP 경로 선택 과정에서 Weight, Local Preference, `AS_PATH` 길이 등은 MED보다 우선합니다. 예를 들어 Tunnel 1의 Local Preference를 200, Tunnel 2를 100으로 설정했다면 AWS가 Tunnel 2의 MED 값을 낮추더라도 FortiGate는 계속 Tunnel 1을 선택합니다.

처음에 정적 라우팅으로 충분하다고 생각했을 때는 파트너사에서 전달받은 IP 대역이 몇 개인지만 고려했습니다. 그런데 **목적지 대역이 하나여도 해당 대역으로 가는 경로는 두 개**입니다. BGP를 사용하면 AWS가 Tunnel 1을 내리기 전에 파트너사의 FortiGate도 응답 경로를 Tunnel 2로 변경할 수 있습니다.

### Tunnel Down

Tunnel 1에 갑자기 장애가 발생했다면 사전에 MED 값을 변경할 수 없습니다. 이 경우 BGP를 사용하더라도 장애를 감지하는 데 시간이 걸립니다.

AWS Site-to-Site VPN의 기본 Keepalive 주기는 10초, Hold Time은 30초입니다. 예를 들어 두 장비가 Hold Time을 30초로 협상했다면 마지막으로 Keepalive나 Update 메시지를 수신한 시점부터 30초가 지나면 BGP 세션을 종료합니다. 이때 해당 세션을 통해 학습한 경로를 삭제하고 나머지 터널을 사용합니다. TCP 연결 종료를 먼저 감지했다면 Hold Time이 만료될 때까지 기다리지 않습니다.

VGW는 동일한 목적지에 대해 두 터널 중 하나를 선택해 트래픽을 전달합니다. TGW에서는 VPN ECMP(Equal Cost Multipath)를 활성화하고 BGP로 동일한 비용의 경로를 학습하면 평상시에도 두 터널에 트래픽을 분산할 수 있습니다. 이 경우에도 장애가 발생한 경로를 제거하기 전까지 해당 터널로 전달한 패킷은 유실될 수 있습니다.

### Troubleshooting

여기까지는 두 터널 중 어느 쪽을 사용하더라도 API를 호출할 수 있다고 가정했습니다. 그런데 평상시 Tunnel 1만 사용하고 있었다면 Tunnel 2를 통해서도 동일한 요청을 처리할 수 있는지 어떻게 확인할까요?

예를 들어 파트너사에서 FortiGate에 Tunnel 1로 들어오는 HTTPS 요청만 허용하고 Tunnel 2에 대한 방화벽 정책을 누락했다고 가정하겠습니다. 평소에는 API 호출에 문제가 없다가 Tunnel 1을 교체하기 위해 트래픽을 Tunnel 2로 전환하는 순간부터 요청이 실패합니다.

이때도 두 터널의 CloudWatch 지표인 `TunnelState`는 모두 `1`일 수 있습니다. BGP 구성에서 이 값은 AWS와 FortiGate 간의 BGP 세션이 `ESTABLISHED` 상태임을 의미합니다. FortiGate에서 API 서버로 전달하는 HTTPS 요청은 해당 세션과 별개로 방화벽 정책을 적용받습니다.

{% include collapse.html title="FortiGate BGP Troubleshooting" open=true %}

FortiGate에서 BGP 세션 및 각 Neighbor에 광고하는 경로를 확인합니다.

```text
get router info bgp summary
get router info bgp neighbors 169.254.10.1 advertised-routes
get router info bgp neighbors 169.254.20.1 advertised-routes
```

두 Neighbor에 모두 `192.168.10.0/24`를 광고하고 있다면 VGW는 Tunnel 2를 선택할 수 있습니다. Tunnel 2에 대한 HTTPS 허용 정책이 없어도 FortiGate가 해당 경로의 광고를 자동으로 철회하지는 않습니다.

Tunnel 1을 사용할 수 있는 상태에서 Tunnel 2를 통한 광고만 철회하면 VGW는 Tunnel 1을 통해 요청을 보냅니다. 이 경우에도 Tunnel 2로 전환하려면 누락된 방화벽 정책을 먼저 확인해야 합니다.

반대로 API 서버에 요청이 도달했는데 응답이 돌아오지 않는다면 FortiGate에서 VPC 대역에 대해 BGP로 학습한 경로와 실제 라우팅 테이블에 등록된 경로를 비교합니다.

```text
get router info bgp network 10.0.0.0/16
get router info routing-table details 10.0.1.10
```

FortiGate에서 VPC로 가는 경로를 Tunnel 2로 전환했다면 `10.0.1.10`에 대한 Next Hop은 `169.254.20.1`입니다. FortiGate가 VGW에 광고하는 경로와 VGW로부터 학습하는 경로는 각각 확인해야 합니다.

{% include collapse.html end=true %}

한편 FortiGate와 파트너사 내부 스위치 간의 연결이 끊어지면 어느 터널로 요청을 보내더라도 API 서버에 도달할 수 없습니다. 두 터널이 이중화하는 구간은 FortiGate와 AWS 사이이므로 API 서버까지의 내부 경로는 별도로 이중화해야 합니다.

## Tunnel Endpoint Lifecycle Control

앞서 살펴본 `AWS_VPN_REDUNDANCY_LOSS` 이벤트는 엔드포인트 교체가 끝난 뒤에 받았습니다. 파트너사와 함께 Tunnel 2를 통한 API 호출을 테스트하고 작업 시간을 조율하려면 교체 전에 알림을 받아야 합니다.

이를 위해 각 터널에 Tunnel Endpoint Lifecycle Control을 활성화합니다. 적용 가능한 업데이트가 생기면 AWS Health에서 `AWS_VPN_TUNNEL_UPDATE_AVAILABLE` 이벤트를 발송합니다.

![두 터널 모두 Up 상태이고 Pending maintenance가 Available인 VPN Connection](https://d2908q01vomqb2.cloudfront.net/5b384ce32d8cdef02bc3a139d4cac0a22bb029e8/2025/11/07/Figure4-1.png)
*[Scaling AWS VPN maintenance with tunnel endpoint lifecycle automation](https://aws.amazon.com/ko/blogs/networking-and-content-delivery/scaling-aws-vpn-maintenance-with-tunnel-endpoint-lifecycle-automation/)*

위 화면에서 두 터널 모두 `Up` 상태이고 `Pending maintenance` 항목은 `Available`입니다. `Maintenance auto applied after`는 `In 8 days`로, 자동 적용 시점까지 8일이 남아 있습니다.

{% include collapse.html title="AWS CLI" open=true %}

AWS CLI에서는 VPN Connection ID와 교체 대상 터널의 Outside IP를 이용해 동일한 정보를 조회할 수 있습니다.

```bash
aws ec2 get-vpn-tunnel-replacement-status \
  --vpn-connection-id "$VPN_CONNECTION_ID" \
  --vpn-tunnel-outside-ip-address "$TUNNEL_OUTSIDE_IP" \
  --query 'MaintenanceDetails'
```

`PendingMaintenance`와 `MaintenanceAutoAppliedAfter` 항목을 확인합니다.

{% include collapse.html end=true %}

위 예시에서는 8일 이내에 원하는 시간에 교체를 진행할 수 있습니다. 이 기간이 지나면 AWS가 이후 유지보수 주기에 맞춰 교체합니다. 단, 긴급 업데이트는 AWS에서 즉시 적용할 수 있습니다.

> 운영 중인 VPN에 Lifecycle Control을 활성화하면 기본적으로 AWS는 해당 터널의 엔드포인트도 교체합니다. 설정만 먼저 적용하려면 [Skip tunnel replacement](https://docs.aws.amazon.com/vpn/latest/s2svpn/enable-elc.html) 옵션을 선택합니다.

### Maintenance Automation

가맹점이나 파트너사마다 작업할 수 있는 시간대가 다르다면 앞서 알림에서 확인한 VPN Connection ID와 Outside IP를 기준으로 대상 터널을 구분하고 작업 일정을 잡을 수 있습니다.

![AWS Health 이벤트 수신 후 Systems Manager Maintenance Window에서 터널 엔드포인트를 교체하는 과정](https://d2908q01vomqb2.cloudfront.net/5b384ce32d8cdef02bc3a139d4cac0a22bb029e8/2025/11/07/Figure8-1.png)
*[Scaling AWS VPN maintenance with tunnel endpoint lifecycle automation](https://aws.amazon.com/ko/blogs/networking-and-content-delivery/scaling-aws-vpn-maintenance-with-tunnel-endpoint-lifecycle-automation/)*

위 AWS 블로그에서는 EventBridge를 통해 AWS Health의 `AWS_VPN_TUNNEL_UPDATE_AVAILABLE` 이벤트를 수신하고 SNS로 담당자에게 알림을 전달합니다. 담당자는 협의한 시간대에 맞춰 AWS Systems Manager의 Maintenance Window에 Automation 작업을 등록합니다. 해당 시간이 되면 Automation에서 Lambda 함수를 호출하여 대상 터널의 엔드포인트를 교체합니다.

위 콘솔 화면처럼 두 터널 모두 교체 대상이라면 한 번에 하나씩 작업합니다. 예를 들어 Tunnel 1을 먼저 교체할 경우, EC2 인스턴스에서 파트너사 API를 호출하고 FortiGate의 트래픽 로그에서 **요청이 실제로 Tunnel 2를 경유했는지** 확인합니다. 응답을 정상적으로 수신했더라도 요청이 계속 Tunnel 1을 경유했다면 앞서 예로 든 Tunnel 2의 방화벽 정책 누락을 발견할 수 없기 때문입니다.

Tunnel 1 교체 후 BGP 세션이 다시 맺어지면 이번에는 Tunnel 1을 통해 같은 API를 호출합니다. EC2 인스턴스에서 응답까지 정상적으로 수신한 것을 확인한 뒤 Tunnel 2를 교체합니다.

이미 교체가 끝난 뒤 AWS Health 이벤트를 받았다면 해당 시간대의 API 호출 로그를 확인합니다. 터널 두 개가 모두 정상인 지금도, 교체 당시 EC2 인스턴스에서 응답을 받지 못해 타임아웃이 발생한 요청이 있었을 수 있기 때문입니다.

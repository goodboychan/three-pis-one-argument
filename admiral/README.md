# Running the family on Admiral

One image, two configurations, one override. Each device's role is only environment variables.

| Fleet | Configuration | Devices |
| --- | --- | --- |
| `family-home` | [family.yml](family.yml) | Raspberry Pi 5 (`kid`), Raspberry Pi 4B (`parent`) |
| `grandpas-house` | [grandpa.yml](grandpa.yml) | Raspberry Pi 3B+ (`grandpa`) |

```sh
admrl apply --compose -f admiral/family.yml
admrl apply --compose -f admiral/grandpa.yml
```

The parent also runs the rounds, so it needs the addresses of the other two. Set them as
an override on that device only, before you assign the configuration to the fleet:

The service is called `app` on purpose: Admiral applies a plain `env.NAME` override to the
service with that name, and silently ignores it when there is none.

```sh
admrl override device <parent> \
  --set env.ROLE=parent \
  --set env.MODERATOR=1 \
  --set env.PEER_GRANDPA=http://<grandpa-address>:8080 \
  --set env.PEER_KID=http://<kid-address>:8080
```

Then assign each configuration to its fleet: in the dashboard, or by setting
`spec.configuration` with `admrl edit fleet <name>`. Reserve the three addresses in your
router, because the parent finds the others by address.

Open `http://<parent-address>:8080/` in a browser to watch: Space asks the family about what the
camera sees and skips to the next line, R plays the last round again.

Plug a USB webcam and a speaker (the 3.5 mm jack) into the parent. Put something in front of it and play a round, or send
a photo of your own:

```sh
curl -X POST "http://<parent-address>:8080/play?format=text"
curl --data-binary @photo.jpg "http://<parent-address>:8080/round?format=text"
```

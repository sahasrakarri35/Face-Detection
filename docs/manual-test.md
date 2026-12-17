# Manual test checklist (web page)

The C++ side is covered by automated tests. This checklist covers what only a
person with a webcam can check. Run the server from the repo root, then open
<http://localhost:8080> in Chrome or Edge.

- [ ] **Camera prompt.** The browser asks for camera access. After you allow it, the
      live video appears and the status pill says **Connected**.
- [ ] **Unknown face.** With no one added, your face gets an amber box labeled
      **Unknown** and a score.
- [ ] **Add yourself.** Open *Add person*, type your name, and click *Capture snapshot*
      5 times, turning your head slightly between clicks. Click *Save*. You appear in
      the People list with "5 photos", and within a second your box turns green
      with your name.
- [ ] **Bad photo.** Start adding a person and upload a photo with no face, or with
      two faces, among 3 photos. Saving shows an inline error naming that photo
      (for example "Photo 2: no face found"), and no one is added.
- [ ] **Someone else.** A second person in view (or a photo of someone on your phone)
      gets their own amber **Unknown** box.
- [ ] **Delete.** Delete yourself from the list and confirm. Within about a second
      your box turns amber **Unknown**.
- [ ] **Reconnect.** Stop the server. The pill shows **Reconnecting…** and the boxes
      disappear. Start the server again. The page reconnects by itself and boxes
      come back.
- [ ] **Camera denied.** In the browser's site settings, block the camera for
      localhost and reload. The page shows the message explaining how to allow it.
- [ ] **No lag build-up.** Leave the page running for 2 minutes and move around. Boxes
      keep following your face with no growing delay; the fps counter stays steady.
- [ ] Cover the camera lens: after about 1.5 s, "The camera is being blocked" appears under the video; uncover it and the message goes away.

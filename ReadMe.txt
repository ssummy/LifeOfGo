Install dependencies once from the root:


npm install
For local or single-player games, start only the client:


npm run dev -w @go-life/client
Vite prints a local URL, usually http://localhost:5173. Open it in a browser.

For online games, also start the server in a second terminal:


npm run start -w @go-life/server
It listens on port 8080. You can change the port with the PORT environment variable. The client connects to ws://<your hostname>:8080. You can point it elsewhere with ?server=ws://host:port in the URL.

To try online play, create a room in one browser tab and copy the share link. Then open that link in a second tab.